"""Contracts for what a sandbox command may take from the machine, and what its answer tells the model.

The server kept the whole output of a command in memory before cutting it at 64 KB: thirty-eight million short lines,
under a second, took it from 34 to 985 MB. The memory limit held each process alone, so four of them passed it
together. A plain workspace lives in /tmp, which is memory, and nothing bounded what a command wrote there. A command
that ran out of time gave back nothing of what it had printed, and a long output lost its end, where the error is.
And commands that full isolation makes harmless were refused by their words.

  * BX1 -- A LONG OUTPUT TAKES NO MEMORY: 200 MB printed, a few MB held; both ends are in the answer.
  * BX2 -- BOTH ENDS: past the cap, the first and the last part, the number of bytes left out between them, cut at
    lines where there are, never inside a character; an output within the cap is given as it was printed, and each
    stream has its own cap.
  * BX3 -- A COMMAND OUT OF TIME GIVES WHAT IT PRINTED, both streams, then says so; the agent's tool shows it.
  * BX4 -- ONE LIMIT FOR THE COMMAND AND ALL IT STARTS: where a systemd scope starts, the memory is bounded together,
    swap excluded, and the per-process limits stand beside it; where none does, those alone, said once.
  * BX5 -- THE SAME, FOR REAL: processes that together pass the limit do not all live, and the answer names the limit.
  * BX6 -- A PLAIN WORKSPACE HAS A SIZE: a command that takes it past the limit is ended and says why, also when it
    closed its output; one that only frees room goes on.
  * BX7 -- THE WORDS REFUSED FOLLOW THE ISOLATION: under bubblewrap with its filter and its limits, only the shorter
    lists; with any of them missing, or a configuration that has no shorter list, all of them; the provision, whose
    network is open, all of them; a one-word command is a word, not the start of another.
  * BX8 -- A FILE ONE WORKSPACE MADE says nothing of another's of the same name, is forgotten with its own workspace,
    and its text is not kept.
  * BX10 -- THE SCOPE ITSELF: its description is ours, never the command, which systemd would write to the system's
    journal; whether one starts is seen on one that holds the same limits; one that no longer starts has the command
    run without it, once, and a command that ran is never run again; one killed as it starts is not left behind.
  * BX11 -- THE SIZE OF A PLAIN WORKSPACE is seen with many files, in a folder closed to us, over short commands, and
    counts a file once whatever its names; a full one says so.
  * BX9 -- WHAT A COMMAND'S ANSWER KEEPS (was SB3, which had a long stderr lose its end).

Local-only (the public distribution ships no tests).
"""
from __future__ import annotations

import signal
import sqlite3
import subprocess
import sys
import threading
import time
import tracemalloc
import types
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_code_execution_in_the_sandbox_contracts as ce_t  # noqa: E402
import test_sandbox_stopped_command_says_so_contracts as sb_t  # noqa: E402
from _isolation import isolate  # noqa: E402

BUDGET_S = {
    "test_bx1_a_long_output_takes_no_memory": 20.0,
    "test_bx2_both_ends_of_a_long_output": 10.0,
    "test_bx3_a_command_out_of_time_gives_what_it_printed": 10.0,
    "test_bx4_one_memory_limit_for_the_command_and_all_it_starts": 10.0,
    "test_bx5_the_memory_limit_for_real": 15.0,
    "test_bx6_a_plain_workspace_has_a_size": 25.0,
    "test_bx7_the_words_refused_follow_the_isolation": 10.0,
    "test_bx8_a_file_of_one_workspace_says_nothing_of_anothers": 10.0,
    "test_bx9_what_a_command_answer_keeps": 15.0,
    "test_bx10_the_scope_itself": 10.0,
    "test_bx11_the_size_of_a_plain_workspace": 25.0,
}

SHIPPED = yaml.safe_load(ce_t.source("config", "sandbox.yaml").read_text(encoding="utf-8"))
MB = 1024 * 1024


@pytest.fixture
def box(tmp_path):
    """(the module, a maker of managers over it): a command runs with no namespace, or in bubblewrap's where
    ``bwrap`` is given: True, or "real" for the one of this machine."""
    package = tmp_path / "copy"
    (package / "config").mkdir(parents=True)
    (package / "config" / "sandbox.yaml").write_text("enabled: false\n", encoding="utf-8")
    copy = package / "sandbox_manager.py"
    copy.write_bytes(ce_t.source("sandbox_manager.py").read_bytes())
    db_utils = types.ModuleType("opti_oignon.db_utils")
    db_utils.safe_connect = lambda path, *a, **k: sqlite3.connect(path)
    loaded, restore = isolate(
        targets={"opti_oignon.sandbox_manager": copy,
                 **{f"opti_oignon.{name}": ce_t.source(f"{name}.py")
                    for name in ("process_secrets", "sandbox_seccomp", "linear_pattern", "file_tools")}},
        seeded={"opti_oignon.db_utils": db_utils})
    sm = loaded["opti_oignon.sandbox_manager"]
    assert sm.sandbox_manager is None, "the import-time singleton must stay off in this window"
    found = sm._detect_bwrap

    def make(bwrap=False, **settings):
        if not bwrap:
            return ce_t._manager(sm, tmp_path, **settings)
        sm._detect_bwrap = found if bwrap == "real" else lambda: (True, "bubblewrap of the contract")
        return sm.SandboxManager(sm.SandboxConfig(**{
            "isolation_backend": "bwrap", "workspace_base": str(tmp_path / "workspaces"),
            "reconcile_on_start": False, "strict_mode": False, "require_degraded_confirmation": False, **settings}))

    try:
        yield sm, make
    finally:
        restore()


def test_bx1_a_long_output_takes_no_memory(box):
    _sm, make = box
    manager = make()
    sid = manager.create_sandbox("bx1").session_id
    tracemalloc.start()
    try:
        done = manager.execute_command(sid, "echo first; yes 'a line of the middle' | head -c 200000000; echo last",
                                       timeout=30)
        _now, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert (done.return_code, done.timed_out, done.truncated_stdout) == (0, False, True)
    assert done.stdout.startswith("first\na line") and done.stdout.endswith("last\n")
    assert peak < 8 * MB, f"{peak // MB} MB held for an output cut at 64 KB"


def test_bx2_both_ends_of_a_long_output(box):
    _sm, make = box
    manager = make(max_output_bytes=1000, max_stderr_bytes=200)
    sid = manager.create_sandbox("bx2").session_id

    whole = manager.execute_command(sid, "head -c 1000 /dev/zero | tr '\\0' a; head -c 200 /dev/zero | tr '\\0' b >&2")
    assert (whole.stdout, whole.stderr) == ("a" * 1000, "b" * 200)
    assert (whole.truncated_stdout, whole.truncated_stderr) == (False, False)

    lines = manager.execute_command(sid, "seq 1000 1999; echo THE ERROR >&2")
    first, _, last = lines.stdout.partition("\n... [OUTPUT TRUNCATED: ")
    left_out, _, last = last.partition(" bytes left out here] ...\n")
    assert first.split("\n") == [str(n) for n in range(1000, 1000 + len(first.split("\n")))]
    kept = last.split("\n")[:-1]
    assert kept[-1] == "1999" and kept == [str(n) for n in range(2000 - len(kept), 2000)]
    assert len(first) + 1 + int(left_out) + len(last) == 5000, "the number of bytes left out is wrong"
    assert 800 <= len(first) + len(last) <= 1000
    assert (lines.truncated_stdout, lines.truncated_stderr, lines.stderr) == (True, False, "THE ERROR\n")

    # one byte past the cap: what the end lacks comes from what was held for the start
    one = manager.execute_command(sid, "seq 1000 1199; echo; echo -n ''")
    assert one.stdout.startswith("1000\n") and one.stdout.endswith("1199\n\n") and one.truncated_stdout

    accents = manager.execute_command(sid, "printf x; for i in $(seq 700); do printf '\\303\\251'; done; printf x")
    assert accents.truncated_stdout and "\ufffd" not in accents.stdout
    assert accents.stdout.startswith("x\u00e9") and accents.stdout.endswith("\u00e9x")


def test_bx3_a_command_out_of_time_gives_what_it_printed(box):
    from opti_oignon.file_tools import _handle_sandbox_bash

    _sm, make = box
    manager = make()
    sid = manager.create_sandbox("bx3").session_id
    late = manager.execute_command(sid, "echo got this far; echo a warning >&2; sleep 40", timeout=1)
    assert (late.timed_out, late.return_code, late.stdout) == (True, -1, "got this far\n")
    assert late.stderr == "a warning\nCommand timed out after 1s"
    said = _handle_sandbox_bash(sid, "echo got this far; sleep 40", 1, _sandbox_manager=manager)
    assert said.startswith("TIMEOUT: Command timed out after 1s") and "got this far" in said


def _launch(manager, monkeypatch, starts):
    """The launch ``_run_bwrap`` asks for, nothing run; ``starts``: whether a scope can be started here."""
    asked = []

    def spawn(argv, **more):
        asked.append((list(argv), more))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(manager, "_scope_starts", lambda: starts)
    monkeypatch.setattr(manager, "_spawn_tracked", spawn)
    result = manager._run_bwrap("true", str(manager._config.workspace_base), 5)
    assert not result.blocked and len(asked) == 1, result
    return asked[0]


def test_bx4_one_memory_limit_for_the_command_and_all_it_starts(box, monkeypatch, caplog):
    sm, make = box
    assert SHIPPED["resource_backend"] == "auto" and SHIPPED["limit_total_memory_bytes"] == 4 * 1024 ** 3
    limits = dict(limit_memory_bytes=300 * MB, limit_total_memory_bytes=500 * MB, nproc_room=77)
    for backend in ("auto", "cgroup"):
        manager = make(bwrap=True, resource_backend=backend, **limits)
        argv, more = _launch(manager, monkeypatch, True)
        scope = argv[:argv.index("--")]
        assert scope[:3] == ["systemd-run", "--user", "--scope"] and "--collect" in scope
        for held in (f"MemoryMax={500 * MB}", "MemorySwapMax=0", "TasksMax=77", "OOMPolicy=continue"):
            assert scope[scope.index(held) - 1] == "-p", held
        assert Path(argv[len(scope) + 1]).name == "bwrap"
        # the per-process limits stand beside it, but not the count of the user's other tasks, which is TasksMax's
        told = subprocess.run([sys.executable, "-c", "import resource as r; print(r.getrlimit(r.RLIMIT_AS)[0], "
                               "r.getrlimit(r.RLIMIT_NPROC) == tuple(map(int, __import__('sys').argv[1:])))",
                               *map(str, __import__("resource").getrlimit(__import__("resource").RLIMIT_NPROC))],
                              preexec_fn=more["preexec_fn"], capture_output=True, text=True, check=True).stdout.split()
        assert told == [str(300 * MB), "True"]

    manager = make(bwrap=True, resource_backend="auto", **limits)
    caplog.clear()
    for _ in range(2):
        argv, more = _launch(manager, monkeypatch, False)
        assert Path(argv[0]).name == "bwrap" and more["preexec_fn"] is not None
    said = [r.getMessage() for r in caplog.records if "each process alone" in r.getMessage()]
    assert len(said) == 1, "the weaker limit is said once"
    for wrong in (None, "4G", True):
        config = sm.SandboxConfig(limit_total_memory_bytes=wrong, plain_limit_bytes=wrong, reconcile_on_start=False)
        assert (config.limit_total_memory_bytes, config.plain_limit_bytes) == (4 * 1024 ** 3, 2 * 1024 ** 3), wrong
    argv, _more = _launch(make(bwrap=True, resource_backend="rlimit", **limits), monkeypatch, True)
    assert Path(argv[0]).name == "bwrap", "rlimit asks for no scope"


def test_bx5_the_memory_limit_for_real(box):
    _sm, make = box
    manager = make(bwrap="real", resource_backend="auto", limit_memory_bytes=512 * MB,
                   limit_total_memory_bytes=150 * MB)
    if not manager.bwrap_in_use or not manager._scope_starts():
        pytest.skip("no bubblewrap, or no systemd user session")
    sid = manager.create_sandbox("bx5").session_id
    Path(manager.get_workspace_path(sid), "four.py").write_text(
        "import os, time\n"
        "for _ in range(4):\n"
        "    if os.fork() == 0:\n"
        "        held = bytearray(b'x') * 90_000_000\n"
        "        time.sleep(1)\n"
        "        os._exit(0)\n"
        "print(sum(os.wait()[1] == 0 for _ in range(4)), 'lived')\n", encoding="ascii")
    four = manager.execute_command(sid, "python3 four.py", timeout=12)
    assert four.return_code == 0 and four.stdout in ("0 lived\n", "1 lived\n", "2 lived\n"), four
    alone = manager.execute_command(sid, "python3 -c \"bytearray(b'x') * 200_000_000\"", timeout=12)
    assert alone.return_code == 137 and "150 MB for the command and all it starts" in alone.stderr, alone
    fine = manager.execute_command(sid, "exit 137", timeout=12)
    assert fine.return_code == 137


def test_bx6_a_plain_workspace_has_a_size(box, tmp_path):
    sm, make = box
    assert SHIPPED["plain_limit_bytes"] == 2 * 1024 ** 3
    manager = make(plain_limit_bytes=8 * MB)
    sid = manager.create_sandbox("bx6").session_id
    place = Path(manager.get_workspace_path(sid))
    slow = "for i in $(seq 60); do head -c 1000000 /dev/zero >> grown; sleep 0.05; done"
    done = manager.execute_command(sid, slow, timeout=20)
    assert (done.stopped, done.return_code) == ("room", -signal.SIGKILL), done
    assert done.stderr.rstrip().endswith("Command stopped: its workspace is full (8 MB): remove files to go on")
    assert 8 * MB < (place / "grown").stat().st_size < 40 * MB
    (place / "grown").unlink()
    silent = manager._spawn_tracked(["bash", "-c", f"exec >&- 2>&-; {slow}"], timeout=20, session_id=sid,
                                    cwd=str(place), env={"PATH": "/usr/bin:/bin"})
    assert silent.stopped == "room" and 8 * MB < (place / "grown").stat().st_size < 40 * MB, silent
    # past the limit already: a command that adds nothing, and one that frees room, go on
    (place / "more").write_bytes(b"x" * 9 * MB)
    freed = manager.execute_command(sid, "sleep 0.7; rm grown; sleep 0.7; echo freed", timeout=20)
    assert (freed.stdout, freed.stopped) == ("freed\n", "")
    grows = manager.execute_command(sid, slow, timeout=20)
    assert grows.stopped == "room"


def test_bx7_the_words_refused_follow_the_isolation(box, monkeypatch):
    sm, make = box
    lists = {key: SHIPPED[key] for key in ("blocked_commands", "blocked_patterns", "isolated_blocked_commands",
                                           "isolated_blocked_patterns")}
    harmless = ("python3 -c 'import os; print(os.getcwd())'", "rm -rf /workspace/build", "rm -rf /tmp/x",
                "cat ../../README.md", "echo `date`", "chown -R me .", "export PATH=$PWD/bin:$PATH", "cat s.sh | sh",
                "cat /proc/cpuinfo", "head -c 9 /dev/urandom | xxd", "ln -s /usr/bin/python3 py", "pkill node",
                "git commit -m 'rm the /old route'", "exec python3 app.py --http 1",
                "python3 -c 'import subprocess; subprocess.run([1])'")
    refused = ("sudo ls", "sudo", "su -", "curl http://a", "wget a", "nc a 1", "echo x | curl a", "echo $(curl a)")
    manager = make(**lists)
    validator = manager._validator
    for command in harmless:
        assert validator.validate(command, isolated=True) == (True, ""), command
        assert validator.validate(command)[0] is False, ("witness: refused without isolation", command)
    for command in refused:
        assert validator.validate(command, isolated=True)[0] is False, command
        assert validator.validate(command)[0] is False, command
    for word in ("sum f", "sudoku.py", "initdb d", "mountpoint /", "ncdu", "curlie", "service_worker.js"):
        assert validator.validate(word, isolated=True) == (True, ""), word
    for word in ("sudo-rs ls", "sudo;ls", "nc\t-l"):
        assert validator.validate(word, isolated=True)[0] is False, word
    for word in ("mkfs.ext4 /x", "sudoedit f", "killall5", "wget2 a", "chmod +sx a"):
        assert validator.validate(word)[0] is False, ("elsewhere every refusal stands", word)
    # a configuration written before the shorter lists keeps every refusal
    older = make(blocked_commands=["chown"], blocked_patterns=["my secret word"])._validator
    assert older.validate("chown a b", isolated=True)[0] is False
    assert older.validate("echo my secret word", isolated=True)[0] is False
    half = make(blocked_commands=["chown"], blocked_patterns=["my secret word"], isolated_blocked_commands=[])._validator
    assert half.validate("chown a b", isolated=True) == (True, "")
    assert half.validate("echo my secret word", isolated=True)[0] is False

    asked = []
    for settings, isolated in (({}, True), ({"seccomp_enabled": False}, False), ({"seccomp_required": False}, False),
                               ({"limits_enabled": False}, False), ({"isolation_backend": "tempdir"}, False)):
        manager = make(bwrap=True, **settings)
        monkeypatch.setattr(manager, "_run_bwrap", lambda *a, **k: sm.CommandResult())
        monkeypatch.setattr(manager, "_run_tempdir", lambda *a, **k: sm.CommandResult())
        monkeypatch.setattr(manager._validator, "validate",
                            lambda command, **more: asked.append(more.get("isolated", False)) or (True, ""))
        sid = manager.create_sandbox("bx7").session_id
        manager.execute_command(sid, "true")
        assert asked.pop() is isolated and not asked, settings
        if isolated:
            monkeypatch.setattr(manager, "_network_gate_allows", lambda: True)
            manager._sessions[sid].network_enabled = True
            manager.execute_provision_command(sid, "true")
            assert asked.pop() is False, "the provision runs with a network: every refusal stands"


def test_bx8_a_file_of_one_workspace_says_nothing_of_anothers(box):
    from opti_oignon.file_tools import _handle_sandbox_create_file

    _sm, make = box
    manager = make(blocked_commands=[], blocked_patterns=[])
    one, two = (manager.create_sandbox(name).session_id for name in ("bx8-one", "bx8-two"))
    text = "import subprocess\nsubprocess.run(['echo', 'x' * 9])\n# " + "a unique tail " * 2000
    assert _handle_sandbox_create_file(one, "main.py", text, _sandbox_manager=manager).startswith("File created")
    assert _handle_sandbox_create_file(two, "main.py", "print('mine')\n",
                                       _sandbox_manager=manager).startswith("File created")
    assert manager.execute_command(one, "python3 main.py").blocked
    assert manager.execute_command(two, "python3 main.py").stdout == "mine\n"
    assert "a unique tail" not in repr(manager._validator._recent_files), "the text of a file is kept in memory"
    manager.destroy_sandbox(two)
    assert manager.execute_command(one, "python3 main.py").blocked, "another's end forgot this workspace's files"
    manager.destroy_sandbox(one)
    assert not manager._validator._recent_files


# A command that ends on its own once the test says so, however slow the machine is
_UNTIL_GO = "while [ ! -e go ]; do sleep 0.01; done"


def _taken(manager, sid, command, answers, then="sleep 40"):
    """``sb_t._running``, back once the command is in the registry too: its process can write before its spawn, late,
    has put it there, and a stop would then find nothing to stop."""
    thread = sb_t._running(manager, sid, command, answers, then=then)
    end = time.monotonic() + 5
    while time.monotonic() < end and not manager._running_procs.get(sid):
        time.sleep(0.01)
    assert manager._running_procs.get(sid), f"the command was never tracked: {answers}"
    return thread


def test_bx9_what_a_command_answer_keeps(tmp_path, monkeypatch):
    sm, _ce, restore = ce_t._window(tmp_path, ce_t._ON)
    try:
        manager = ce_t._manager(sm, tmp_path, max_stderr_bytes=64)
        sid = manager.create_sandbox("bx9").session_id
        itself = manager.execute_command(sid, "echo a; kill -9 $$; echo b")
        alone = []
        sb_t._spawning(manager, sid, "kill -9 $$", alone).join(timeout=8)
        own = manager.execute_command(sid, "echo fine; echo own >&2; exit 4")
        late = manager.execute_command(sid, "sleep 40", timeout=1)
        # A stderr past its cap, then the stop
        capped = []
        thread = _taken(manager, sid, "head -c 200 /dev/zero | tr '\\0' e >&2", capped)
        manager.stop_command(sid)
        thread.join(timeout=8)
        # A leader that ended -- exited, or killed itself -- while a job of its group holds its output: the stop or
        # the destroy kills the job, and the command is answered as its leader ended
        holding = {}
        for name, end, word in (("exited", "exit 0", "stop"), ("killed", "kill -9 $$", "stop"),
                                ("destroyed", "kill -9 $$", "destroy")):
            held_sid = sid if word == "stop" else manager.create_sandbox("bx9-held").session_id
            got = []
            hold = sb_t._spawning(manager, held_sid, f"sleep 40 & : > {name}; {end}", got)
            ended = sb_t._ready(manager.get_workspace_path(held_sid), name) and sb_t._leader_ended(manager, held_sid)
            took = (manager.stop_command if word == "stop" else manager.destroy_sandbox)(held_sid)
            hold.join(timeout=8)
            holding[name] = (ended, took, got)
        # A stop or a destroy that takes a command already ended on its own and reaped, before its spawn untracks it
        reaped = {}
        for word in ("stop", "destroy"):
            sid = manager.create_sandbox(f"bx9-{word}").session_id
            waiting, through, untrack = threading.Event(), threading.Event(), manager._untrack

            def held_untrack(proc, session_id, sid=sid, waiting=waiting, through=through, untrack=untrack):
                if session_id == sid:
                    waiting.set()
                    through.wait(5)
                return untrack(proc, session_id)

            monkeypatch.setattr(manager, "_untrack", held_untrack)
            got = []
            thread = _taken(manager, sid, "true", got, then=_UNTIL_GO)
            (Path(manager.get_workspace_path(sid)) / "go").touch()
            at_gate = waiting.wait(5)
            took = (manager.stop_command if word == "stop" else manager.destroy_sandbox)(sid)
            through.set()
            thread.join(timeout=8)
            monkeypatch.setattr(manager, "_untrack", untrack)
            reaped[word] = (at_gate, took, got)
        # A leader that ends on its own between the stop's look and its kill
        sid = manager.create_sandbox("bx9-late").session_id
        real_kill = sm._kill_group

        def late_kill(proc):
            (Path(manager.get_workspace_path(sid)) / "go").touch()
            end = time.monotonic() + 5
            while time.monotonic() < end and sb_t._state(proc.pid) not in ("Z", None):
                time.sleep(0.01)
            real_kill(proc)

        monkeypatch.setattr(sm, "_kill_group", late_kill)
        slow = []
        thread = _taken(manager, sid, "true", slow, then=_UNTIL_GO)
        slow_took = manager.stop_command(sid)
        thread.join(timeout=8)
        monkeypatch.setattr(sm, "_kill_group", real_kill)
        marks = dict(getattr(manager, "_stopped", {}))
    finally:
        restore()
    assert (itself.stdout, itself.stderr.strip(), getattr(itself, "stopped", None)) == ("a\n", "", ""), (
        f"a command that killed itself is answered otherwise: {itself!r}")
    assert len(alone) == 1 and (alone[0].returncode, getattr(alone[0], "stopped", None)) == (-signal.SIGKILL, ""), (
        f"a command whose leader killed itself is told stopped: {alone}")
    assert (own.stdout, own.stderr, own.return_code, getattr(own, "stopped", None)) == ("fine\n", "own\n", 4, ""), (
        f"a command that ended on its own is answered otherwise: {own!r}")
    assert (late.timed_out, late.stderr, late.return_code, getattr(late, "stopped", None)) == (
        True, "Command timed out after 1s", -1, ""), f"a timeout is answered otherwise: {late!r}"
    said = sb_t._said(capped)
    assert said == (
        "", "e" * 32 + "\n... [STDERR TRUNCATED: 136 bytes left out here] ...\n" + "e" * 32 + "\n" + sb_t._STOP_LINE, "stop", -signal.SIGKILL, False), (
        f"a stopped command's stderr past its cap is answered otherwise: {said}")
    assert capped[0].truncated_stderr is True
    for name, code in (("exited", 0), ("killed", -signal.SIGKILL), ("destroyed", -signal.SIGKILL)):
        ended, took, got = holding[name]
        assert ended and took is True and len(got) == 1, (name, ended, took, got)
        assert (got[0].returncode, getattr(got[0], "stopped", None)) == (code, ""), (
            f"a command whose leader had ended ({name}) when the word came is told stopped: {got[0]!r}")
    for word, (at_gate, took, got) in reaped.items():
        assert at_gate and took is True, f"the {word} never took a command already reaped: {(at_gate, took)}"
        assert sb_t._said(got) == ("", "", "", 0, False), (
            f"a {word} that took a command already reaped says it stopped it: {sb_t._said(got)}")
    assert slow_took is True and sb_t._said(slow) == ("", "", "", 0, False), (
        f"a leader that ended on its own before the stop's kill is told stopped: {slow_took} {sb_t._said(slow)}")
    assert marks == {}, f"a mark outlived its process: {marks}"


def _systemd(folder, says):
    """A stand-in for systemd-run in ``folder``: it notes how it is called, then does ``says``."""
    folder.mkdir(exist_ok=True)
    for name, act in (("systemd-run", says), ("systemctl", "exit 0")):
        path = folder / name
        path.write_text(f'#!/bin/bash\nprintf "%s\\n" "{name} $*" >> {folder}/calls\n{act}\n', encoding="ascii")
        path.chmod(0o755)


def test_bx10_the_scope_itself(box, tmp_path, monkeypatch):
    sm, make = box
    if not sm._detect_bwrap()[0]:
        pytest.skip("no bubblewrap")
    held = sm._systemd_run_prefix(sm.SandboxConfig(reconcile_on_start=False), "a.scope")
    assert "--description=Opti-Oignon sandbox" in held and "--unit=a.scope" in held

    # what a scope starts: everything after its "--"; "probe" reads limits, a command is bubblewrap
    passes = 'while [ "$1" != -- ]; do shift; done; shift; '
    limits = passes + 'case "$1" in sh) echo 150000000; echo 77;; *) exec "$@";; esac'
    bin_ = tmp_path / "bin"
    monkeypatch.setenv("PATH", f"{bin_}:/usr/bin:/bin")
    settings = dict(bwrap="real", resource_backend="auto", limit_total_memory_bytes=150_000_000, nproc_room=77)

    def ran(says, command="echo ran >> count; echo out"):
        (bin_ / "calls").unlink(missing_ok=True)
        _systemd(bin_, says)
        done = manager.execute_command(sid, command, timeout=8)
        return done, (bin_ / "calls").read_text().splitlines() if (bin_ / "calls").exists() else []

    for says, scoped in ((limits, True), (passes + 'exec "$@"', False), ("echo 'Unknown assignment' >&2; exit 1", False),
                         (passes + 'case "$1" in sh) echo max; echo 77;; *) exec "$@";; esac', False)):
        manager = make(**settings)
        sid = manager.create_sandbox("bx10").session_id
        done, calls = ran(says)
        assert (done.return_code, done.stdout) == (0, "out\n"), (says, done)
        assert len(calls) == (2 if scoped else 1), ("the probe alone, or the probe then the command", calls)
        assert all("OOMPolicy=continue" in call and "--description=Opti-Oignon sandbox" in call for call in calls)

    # one that started, and no longer does: the command runs once, without it
    manager = make(**settings)
    sid = manager.create_sandbox("bx10-later").session_id
    count = Path(manager.get_workspace_path(sid), "count")
    assert ran(limits)[0].stdout == "out\n"
    done, calls = ran("echo 'Failed to connect to user scope bus' >&2; exit 1")
    assert (done.return_code, done.stdout, done.stderr) == (0, "out\n", "") and count.read_text() == "ran\n" * 2
    # one that started: a command that fails, and says what systemd would, is not run again
    manager = make(**settings)
    sid = manager.create_sandbox("bx10-fails").session_id
    count = Path(manager.get_workspace_path(sid), "count")
    done, calls = ran(limits, "echo ran >> count; echo 'Failed to connect to user scope bus' >&2; exit 1")
    assert done.return_code == 1 and count.read_text() == "ran\n" and len(calls) == 2
    # one ended by its time: its scope is stopped by its name
    (bin_ / "calls").unlink()
    late = manager.execute_command(sid, "sleep 40", timeout=1)
    calls = (bin_ / "calls").read_text().splitlines()
    unit = next(word for word in calls[0].split() if word.startswith("--unit=")).removeprefix("--unit=")
    assert late.timed_out and calls[1] == f"systemctl --user --no-block stop {unit}"


def test_bx11_the_size_of_a_plain_workspace(box):
    _sm, make = box
    manager = make(plain_limit_bytes=20 * MB)
    slow = "for i in $(seq 60); do head -c 1000000 /dev/zero >> {}; sleep 0.03; done"

    def place(name):
        sid = manager.create_sandbox(name).session_id
        return sid, Path(manager.get_workspace_path(sid))

    # more files than the page's own count reads, then a folder that grows
    sid, many = place("bx11-many")
    (many / "a").mkdir()
    for n in range(10_500):
        (many / "a" / str(n)).touch()
    (many / "z").mkdir()
    done = manager.execute_command(sid, slow.format("z/grown"), timeout=20)
    assert done.stopped == "room" and (many / "z" / "grown").stat().st_size < 50 * MB
    manager.destroy_sandbox(sid)

    # commands that end before a look: the first says the workspace is full, those after add almost nothing
    sid, short = place("bx11-short")
    said = [manager.execute_command(sid, f"head -c 30000000 /dev/zero > f{n}", timeout=20) for n in range(4)]
    assert all("This workspace is full (20 MB): remove files before writing more" in one.stderr
               or one.stopped == "room" for one in said), said
    fine = manager.execute_command(sid, "rm f*; echo freed", timeout=20)
    assert (fine.stdout, fine.stderr) == ("freed\n", "")
    manager.destroy_sandbox(sid)
    assert not manager._plain_seen

    # a folder the command closed to us
    sid, _frozen = place("bx11-frozen")
    done = manager.execute_command(sid, "mkdir d; exec 9> d/grown; chmod 0 d; for i in $(seq 60); do "
                                        "head -c 1000000 /dev/zero >&9; sleep 0.03; done", timeout=20)
    assert done.stopped == "room"
    manager.destroy_sandbox(sid)

    # one file of three names
    sid, _linked = place("bx11-linked")
    done = manager.execute_command(sid, "head -c 12000000 /dev/zero > a; ln a b; ln a c; sleep 0.5; echo fine",
                                   timeout=20)
    assert (done.stdout, done.stderr, done.stopped) == ("fine\n", "", "")
