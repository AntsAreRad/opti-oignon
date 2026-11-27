"""Contracts of the room a plugin worker and a sandbox command may grow into above the user's tasks (block 277c).

RLIMIT_NPROC counts every task of the real user, system-wide: an absolute cap of 4096 kept every plugin and every
sandbox from starting once the desktop ran more than that (PB12, red on 26 November). The server now counts the real
user's tasks just before a launch (``/proc/<pid>/status``: the real Uid, the sum of Threads) and installs the count
plus a room: ``process_room`` (plugins.yaml, 256) and ``nproc_room`` (sandbox.yaml, 2048), each within 16 .. 8192 and
never above the hard limit in place. The room is not reserved: a task of the user born after the launch eats it.

  * PN1 -- A PLUGIN WORKER: RLIMIT_NPROC is the count plus process_room (the count stood in for).
  * PN2 -- A SANDBOX COMMAND (the rlimit backend): RLIMIT_NPROC is the count plus nproc_room.
  * PN3 -- THE COUNT CANNOT BE HAD: the launch is refused by name, nothing launched, both.
  * PN4 -- THE ROOM BOUNDED: 16 .. 8192; a value that is not a whole number gives the shipped one, said; both.
  * PN5 -- AN OLD KEY (max_processes, limit_nproc) IS NOT READ: the room stays the shipped one, the warning names it.
  * PN6 -- THE CGROUP BACKEND: TasksMax is nproc_room (the scope counts its own tasks alone).
  * PN7 -- THE READER: the threads of the real uid, a process's every thread, a setuid one the user launched (its
    real uid the user's, its effective another) included; another uid's none, a process whose effective uid alone is
    the user's none; a process gone meanwhile skipped; /proc that cannot be listed, or this process's own status that
    cannot be read, refused by name; both readers alike (review 1).
  * PN8 -- OO_RLIMIT_NPROC ANNOUNCES THE VALUE INSTALLED.
  * PN9 -- REAL BUBBLEWRAP: a plugin starts whatever the desktop runs (the count said); in the same pass, an absolute
    cap 64 below the count fails (EAGAIN; 64, so the desktop's tasks cannot race it) and the count plus the room
    starts (review 1).
  * PN10 -- REAL BUBBLEWRAP: forks in a plugin stop on EAGAIN, stopped by the kernel: within three times the room
    (the room counts from the launch, and a desktop task that ends gives one back), never the loop's 4096 a worker
    without RLIMIT_NPROC reaches; PN1, PN2 and PN8 hold the exact value (review 1).
  * PN11 -- TWO LAUNCHES: the second's tasks eat the first's room (shown by stand-ins), and the documents say the
    room is not reserved.
  * PN12 -- IN A PID NAMESPACE (NSpid of more than one field): refused by name, both.
  * PN13 -- A HARD LIMIT TOO LOW (less than 16 above the count): refused by name, both; the sandbox's hook bounds
    every limit by the hard limit in place, as the plugins' does.
  * PN14 -- THE OLD KEY'S WARNING SAYS ITS VALUE IS NOT APPLIED, and names the new key.
  * PN15 -- THE API AND THE SCREEN SHOW THE ROOM, no absolute cap.
  * PN16 -- PB6 UNDER THE ROOM (supersedes PB6 of test_plugin_bwrap_isolation_contracts, which pinned an absolute
    4096): the worker runs under the lower of manifest and ceiling, its processes under the count plus the room.
  * PN17 -- EG1 WITH THE ROOM (supersedes EG1 of test_sandbox_egress_gate_contracts, whose stand-in configuration
    named limit_nproc alone): the status's network answer is fail-secure.
  * PN18 -- THE CHANGELOG SAYS IT, under Fixed.
"""
import importlib
import logging
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_bulbe_pins_the_sandbox_contracts as bu  # noqa: E402
import test_plugin_bwrap_isolation_contracts as pb  # noqa: E402
import test_sandbox_egress_gate_contracts as eg  # noqa: E402

BUDGET_S = {
    "test_pn1_a_plugin_worker_gets_the_count_plus_its_room": 6.0,
    "test_pn2_a_sandbox_command_gets_the_count_plus_its_room": 4.0,
    "test_pn3_a_count_that_cannot_be_had_refuses_the_launch_by_name": 4.0,
    "test_pn4_the_room_is_bounded_and_a_value_not_whole_gives_the_shipped_one": 4.0,
    "test_pn5_an_old_key_is_not_read": 4.0,
    "test_pn6_the_cgroup_backend_bounds_the_scope_by_the_room": 3.0,
    "test_pn7_the_reader_counts_the_threads_of_the_real_uid[plugin]": 2.0,
    "test_pn7_the_reader_counts_the_threads_of_the_real_uid[sandbox]": 3.0,
    "test_pn8_the_announced_value_is_the_installed_one": 4.0,
    "test_pn9_under_real_bubblewrap_a_plugin_starts_and_an_absolute_cap_below_the_count_does_not": 10.0,
    "test_pn10_under_real_bubblewrap_forks_stop_within_the_room": 10.0,
    "test_pn11_two_launches_share_the_room_and_the_documents_say_so": 3.0,
    "test_pn12_in_a_pid_namespace_the_count_is_refused[plugin]": 2.0,
    "test_pn12_in_a_pid_namespace_the_count_is_refused[sandbox]": 3.0,
    "test_pn13_a_hard_limit_too_low_is_refused_and_the_hook_bounds_by_the_hard_limit": 4.0,
    "test_pn14_the_old_keys_warning_says_not_applied": 4.0,
    "test_pn15_the_api_and_the_screen_show_the_room": 4.0,
    "test_pn16_the_worker_runs_under_the_lower_of_manifest_and_ceiling_and_the_room": 8.0,
    "test_pn17_status_network_answer_is_fail_secure_with_the_room": 3.0,
    "test_pn18_the_changelog_says_it": 1.0,
}

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
NPROC = "import resource; print(*resource.getrlimit(resource.RLIMIT_NPROC))"
FORKS = '''
import errno
import os
import signal
import time


def hook_pre_inference(context):
    kids, stopped = [], "none"
    try:
        while len(kids) < 4096:
            pid = os.fork()
            if pid == 0:
                time.sleep(30)
                os._exit(0)
            kids.append(pid)
    except OSError as exc:
        stopped = errno.errorcode.get(exc.errno, str(exc.errno))
    finally:
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for pid in kids:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass
    return {"forked": len(kids), "stopped": stopped}
'''


def _iso():
    return importlib.import_module("opti_oignon.plugin_isolation")


def _sandbox(tmp_path):
    """The sandbox manager in the Bulbe suite's window (its singleton off), Daily."""
    return bu._window(tmp_path, bu._Mode(False))


def _limits_of(preexec, *before):
    """RLIMIT_NPROC (soft, hard) of a child that ran ``before`` then ``preexec`` between fork and exec."""
    def both():
        for step in before:
            step()
        preexec()

    out = subprocess.run([sys.executable, "-c", NPROC], preexec_fn=both, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stderr[-400:]
    return tuple(int(x) for x in out.stdout.split())


def _fake_proc(root, own="NSpid:\t4242\n", rows=()):
    """A /proc: this process's own status (``own`` added), and ``rows`` of (name, real uid, effective uid, threads),
    a None uid making a folder without a status (a process gone meanwhile)."""
    uid = os.getuid()
    (root / "self").mkdir(parents=True)
    (root / "self" / "status").write_text(f"Name:\tpython3\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n{own}Threads:\t1\n",
                                          encoding="utf-8")
    for name, real, effective, threads in rows:
        (root / name).mkdir()
        if real is not None:
            (root / name / "status").write_text(
                f"Name:\tx\nUmask:\t0022\nUid:\t{real}\t{effective}\t{real}\t{real}\nThreads:\t{threads}\n",
                encoding="utf-8")
    return root


def _reader(kind, tmp_path):
    if kind == "plugin":
        return _iso(), None
    return _sandbox(tmp_path)


def test_pn1_a_plugin_worker_gets_the_count_plus_its_room(tmp_path, monkeypatch):
    iso = _iso()
    count = iso._user_tasks() + 7
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": count)
    ceilings = iso.ProcessLimits(process_room=40)
    plugin = pb._make_plugin(tmp_path, "pnroom")
    manager = pb._manager(tmp_path, pb._posture(iso.MODE_DIRECT, strict=False), ceilings)
    try:
        process = manager.start_plugin("pnroom", plugin, "entry_point.py")
        hard = pb._proc_hard_limits(process.process.pid)
        assert hard["Max processes"] == count + 40, (hard["Max processes"], count)
    finally:
        manager.stop_all()


def test_pn2_a_sandbox_command_gets_the_count_plus_its_room(tmp_path):
    sm, restore = _sandbox(tmp_path)
    try:
        count = sm._user_tasks() + 9
        sm._user_tasks = lambda proc="/proc": count
        preexec = sm._make_rlimit_preexec(sm.SandboxConfig(nproc_room=50, reconcile_on_start=False))
        assert _limits_of(preexec) == (count + 50, count + 50)
    finally:
        restore()


def test_pn3_a_count_that_cannot_be_had_refuses_the_launch_by_name(tmp_path, monkeypatch):
    iso = _iso()

    def unreadable(proc="/proc"):
        raise iso.TaskCountError("cannot count the user's processes: /proc cannot be listed (stand-in)")

    monkeypatch.setattr(iso, "_user_tasks", unreadable)
    calls = pb._record_popen(monkeypatch)
    manager = pb._manager(tmp_path, pb._posture(iso.MODE_DIRECT, strict=False))
    try:
        with pytest.raises(iso.PluginIsolationError, match="cannot count the user's processes"):
            manager.start_plugin("pncount", pb._make_plugin(tmp_path, "pncount"), "entry_point.py")
    finally:
        manager.stop_all()
    assert calls == []
    sm, restore = _sandbox(tmp_path)
    try:
        def unread(proc="/proc"):
            raise sm.TaskCountError("cannot count the user's processes: /proc cannot be listed (stand-in)")

        sm._user_tasks = unread
        manager = bu._manager(sm, tmp_path, bwrap=True, isolation_backend="auto", limits_enabled=True)
        launched = bu._launches(manager)
        workspace = tmp_path / "ws"
        workspace.mkdir()
        result = manager._run_bwrap("true", str(workspace), 5)
    finally:
        restore()
    assert launched == [] and result.blocked and result.return_code != 0
    assert "cannot count the user's processes" in result.block_reason, result


def _plugins_yaml(tmp_path, body):
    path = tmp_path / "plugins.yaml"
    path.write_text("subprocess:\n  limit_ceilings:\n" + body, encoding="utf-8")
    return path


def _sandbox_yaml(sm, tmp_path, body):
    path = tmp_path / "sandbox.yaml"
    path.write_text("enabled: false\nreconcile_on_start: false\n" + body, encoding="utf-8")
    sm._CONFIG_PATH = str(path)
    return sm._load_config()


def test_pn4_the_room_is_bounded_and_a_value_not_whole_gives_the_shipped_one(tmp_path, caplog):
    iso = _iso()
    assert iso.ProcessLimits().process_room == 256
    assert iso.load_ceilings(_plugins_yaml(tmp_path, "    process_room: 5\n")).process_room == 16
    assert iso.load_ceilings(_plugins_yaml(tmp_path, "    process_room: 100000\n")).process_room == 8192
    with caplog.at_level(logging.WARNING):
        assert iso.load_ceilings(_plugins_yaml(tmp_path, "    process_room: many\n")).process_room == 256
    assert any("process_room" in r.getMessage() for r in caplog.records), caplog.text
    sm, restore = _sandbox(tmp_path)
    try:
        assert sm.SandboxConfig(reconcile_on_start=False).nproc_room == 2048
        assert _sandbox_yaml(sm, tmp_path, "nproc_room: 5\n").nproc_room == 16
        assert _sandbox_yaml(sm, tmp_path, "nproc_room: 100000\n").nproc_room == 8192
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _sandbox_yaml(sm, tmp_path, "nproc_room: many\n").nproc_room == 2048
            assert sm.SandboxConfig(nproc_room=True, reconcile_on_start=False).nproc_room == 2048
    finally:
        restore()
    assert sum("nproc_room" in r.getMessage() for r in caplog.records) >= 2, caplog.text


def test_pn5_an_old_key_is_not_read(tmp_path, caplog):
    iso = _iso()
    with caplog.at_level(logging.WARNING):
        read = iso.load_ceilings(_plugins_yaml(tmp_path, "    max_processes: 64\n"))
    assert read.process_room == 256
    assert any("max_processes" in r.getMessage() and "process_room" in r.getMessage() for r in caplog.records)
    sm, restore = _sandbox(tmp_path)
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            config = _sandbox_yaml(sm, tmp_path, "limit_nproc: 64\n")
        assert config.nproc_room == 2048 and not hasattr(config, "limit_nproc")
    finally:
        restore()
    assert any("limit_nproc" in r.getMessage() and "nproc_room" in r.getMessage() for r in caplog.records)


def test_pn6_the_cgroup_backend_bounds_the_scope_by_the_room(tmp_path):
    sm, restore = _sandbox(tmp_path)
    try:
        prefix = sm._systemd_run_prefix(sm.SandboxConfig(nproc_room=300, reconcile_on_start=False))
    finally:
        restore()
    assert "TasksMax=300" in prefix and not any(str(t).startswith("TasksMax=4096") for t in prefix)


@pytest.mark.parametrize("kind", ["plugin", "sandbox"])
def test_pn7_the_reader_counts_the_threads_of_the_real_uid(tmp_path, kind):
    module, restore = _reader(kind, tmp_path)
    try:
        uid = os.getuid()
        proc = _fake_proc(tmp_path / "proc", rows=(
            ("100", uid, uid, 3), ("101", uid, uid, 1), ("102", uid, uid + 1, 2), ("200", uid + 1, uid + 1, 9),
            ("201", uid + 1, uid, 5), ("300", None, None, 0), ("cpuinfo", uid, uid, 50)))
        assert module._user_tasks(str(proc)) == 6
        with pytest.raises(module.TaskCountError, match="cannot count the user's processes"):
            module._user_tasks(str(tmp_path / "absent"))
        (proc / "self" / "status").unlink()
        with pytest.raises(module.TaskCountError, match="cannot count the user's processes"):
            module._user_tasks(str(proc))
        assert module._user_tasks() > 0
    finally:
        if restore is not None:
            restore()


def test_pn8_the_announced_value_is_the_installed_one(tmp_path, monkeypatch):
    iso = _iso()
    count = iso._user_tasks() + 11
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": count)
    calls = pb._record_popen(monkeypatch)
    manager = pb._manager(tmp_path, pb._posture(iso.MODE_DIRECT, strict=False), iso.ProcessLimits(process_room=70))
    try:
        with pytest.raises(Exception):
            manager.start_plugin("pnannounce", pb._make_plugin(tmp_path, "pnannounce"), "entry_point.py")
    finally:
        manager.stop_all()
    assert calls and calls[-1]["env"]["OO_RLIMIT_NPROC"] == str(count + 70)
    assert _limits_of(calls[-1]["preexec_fn"]) == (count + 70, count + 70)


def _probe_argv():
    argv = ["bwrap"]
    for path in ("/usr", "/bin", "/lib", "/lib64"):
        if os.path.exists(path):
            argv += ["--ro-bind", path, path]
    return argv + ["--dev", "/dev", "--proc", "/proc", "--unshare-pid", "--unshare-net", "--die-with-parent", "true"]


def _capped(cap):
    def apply():
        resource.setrlimit(resource.RLIMIT_NPROC, (cap, cap))
    return apply


def test_pn9_under_real_bubblewrap_a_plugin_starts_and_an_absolute_cap_below_the_count_does_not(tmp_path):
    can_run, why = pb._bwrap_can_run()
    if not can_run:
        pytest.skip(why)
    iso = _iso()
    count = iso._user_tasks()
    print(f"the user runs {count} tasks; the old absolute cap was 4096"
          + ("" if count > 4096 else ": under it, so the start alone proves less tonight"))
    name = "pnstart"
    plugin = pb._make_plugin(tmp_path, name)
    posture = pb._posture(iso.MODE_BWRAP, seccomp=platform.machine() in ("x86_64", "amd64"))
    manager = pb._manager(tmp_path, posture)
    try:
        manager.start_plugin(name, plugin, "entry_point.py")
        assert manager.call_hook(name, "pre_inference", {"data": {}})["marker"] == "ran"
    finally:
        manager.stop_all()
    below = iso._user_tasks() - 64
    refused = subprocess.run(_probe_argv(), preexec_fn=_capped(below), capture_output=True, text=True, timeout=30)
    assert refused.returncode != 0, ("an absolute cap 64 below the count must fail", below)
    assert "Resource temporarily unavailable" in refused.stderr, refused.stderr[-300:]
    room = iso.load_ceilings().process_room
    started = subprocess.run(_probe_argv(), preexec_fn=_capped(iso._user_tasks() + room), capture_output=True,
                             text=True, timeout=30)
    assert started.returncode == 0, started.stderr[-300:]


def test_pn10_under_real_bubblewrap_forks_stop_within_the_room(tmp_path):
    can_run, why = pb._bwrap_can_run()
    if not can_run:
        pytest.skip(why)
    iso = _iso()
    posture = pb._posture(iso.MODE_BWRAP, seccomp=platform.machine() in ("x86_64", "amd64"))
    manager = pb._manager(tmp_path, posture, iso.ProcessLimits(process_room=64))
    name = "pnforks"
    try:
        manager.start_plugin(name, pb._make_plugin(tmp_path, name, entry=FORKS), "entry_point.py")
        out = manager.call_hook(name, "pre_inference", {"data": {}})
    finally:
        manager.stop_all()
    assert out["stopped"] == "EAGAIN" and 0 < out["forked"] <= 3 * 64, out


def test_pn11_two_launches_share_the_room_and_the_documents_say_so(tmp_path, monkeypatch):
    iso = _iso()
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": 1000)
    monkeypatch.setattr(iso, "_hard_nproc", lambda: None)
    first = iso.nproc_cap(256)
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": 1000 + 30)     # the second launch's 30 tasks
    second = iso.nproc_cap(256)
    assert (first, second) == (1256, 1286)
    assert first - (1000 + 30) == 256 - 30, "the first launch's room is what the second's tasks left of it"
    sm, restore = _sandbox(tmp_path)
    try:
        sm._user_tasks = lambda proc="/proc": 1000
        sm._hard_nproc = lambda: None
        assert sm.nproc_cap(2048) == 3048
    finally:
        restore()
    flat = {name: " ".join(path.read_text(encoding="utf-8").split()) for name, path in (
        ("plugins", ROOT / "opti_oignon" / "config" / "plugins.yaml"),
        ("sandbox", ROOT / "opti_oignon" / "config" / "sandbox.yaml"), ("security", ROOT / "SECURITY.md"))}
    for name, text in flat.items():
        assert "not reserved" in text, name


@pytest.mark.parametrize("kind", ["plugin", "sandbox"])
def test_pn12_in_a_pid_namespace_the_count_is_refused(tmp_path, kind):
    module, restore = _reader(kind, tmp_path)
    try:
        proc = _fake_proc(tmp_path / "proc", own="NSpid:\t4242\t7\n", rows=(
            ("100", os.getuid(), os.getuid(), 2), ("102", os.getuid(), os.getuid() + 1, 2)))
        with pytest.raises(module.TaskCountError, match="namespace"):
            module._user_tasks(str(proc))
    finally:
        if restore is not None:
            restore()


def test_pn13_a_hard_limit_too_low_is_refused_and_the_hook_bounds_by_the_hard_limit(tmp_path, monkeypatch):
    iso = _iso()
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": 5000)
    monkeypatch.setattr(iso, "_hard_nproc", lambda: 5010)
    with pytest.raises(iso.TaskCountError, match="hard limit"):
        iso.nproc_cap(256)
    monkeypatch.setattr(iso, "_hard_nproc", lambda: 5100)
    assert iso.nproc_cap(256) == 5100
    sm, restore = _sandbox(tmp_path)
    try:
        sm._user_tasks = lambda proc="/proc": 5000
        sm._hard_nproc = lambda: 5015
        with pytest.raises(sm.TaskCountError, match="hard limit"):
            sm.nproc_cap(2048)
        sm._user_tasks = lambda proc="/proc": 100
        sm._hard_nproc = lambda: None
        config = sm.SandboxConfig(nproc_room=50, limit_fsize_bytes=1024 ** 3, reconcile_on_start=False)
        preexec = sm._make_rlimit_preexec(config)
    finally:
        restore()

    def lower():
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 * MIB, 2 * MIB))

    out = subprocess.run([sys.executable, "-c", "import resource; print(*resource.getrlimit(resource.RLIMIT_FSIZE))"],
                         preexec_fn=lambda: (lower(), preexec()), capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and out.stdout.split() == [str(2 * MIB)] * 2, (out.returncode, out.stderr[-300:])


def test_pn14_the_old_keys_warning_says_not_applied(tmp_path, caplog):
    iso = _iso()
    with caplog.at_level(logging.WARNING):
        iso.load_ceilings(_plugins_yaml(tmp_path, "    max_processes: 64\n"))
    plugin = [r.getMessage() for r in caplog.records if "max_processes" in r.getMessage()]
    assert plugin and "NOT applied" in plugin[0] and "64" in plugin[0], plugin
    sm, restore = _sandbox(tmp_path)
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _sandbox_yaml(sm, tmp_path, "limit_nproc: 64\n")
    finally:
        restore()
    sandbox = [r.getMessage() for r in caplog.records if "limit_nproc" in r.getMessage()]
    assert sandbox and "NOT applied" in sandbox[0] and "64" in sandbox[0], sandbox


def test_pn15_the_api_and_the_screen_show_the_room():
    ctx = eg._load()
    try:
        manager = eg._Manager()
        manager.config.nproc_room = 2048
        eg._wire(ctx, manager)
        response = ctx.mod.get_sandbox_status()
    finally:
        ctx.restore()
    assert response.nproc_room == 2048 and not hasattr(response, "limit_nproc")
    strip = (ROOT / "frontend" / "src" / "lib" / "components" / "panels" / "SandboxSettingsStrip.svelte").read_text(
        encoding="utf-8")
    types_ts = (ROOT / "frontend" / "src" / "lib" / "types.ts").read_text(encoding="utf-8")
    assert "status?.nproc_room" in strip and "limit_nproc" not in strip and "procs" not in strip
    assert "room: {status?.nproc_room ?? 'n/a'} tasks" in strip
    assert "nproc_room?: number | null;" in types_ts and "limit_nproc" not in types_ts


def test_pn16_the_worker_runs_under_the_lower_of_manifest_and_ceiling_and_the_room(tmp_path, monkeypatch):
    """PN16 -- PB6 under the room: PB6 word for word, but for the processes: the ceilings carry a room, and the
    worker's processes are bounded by the count (stood in for) plus that room, no longer by an absolute 4096."""
    import types

    iso = _iso()
    count = iso._user_tasks() + 3
    monkeypatch.setattr(iso, "_user_tasks", lambda proc="/proc": count)
    ceilings = iso.ProcessLimits(
        cpu_time_seconds=20,
        memory_bytes=512 * MIB,
        max_file_descriptors=48,
        process_room=96,
        max_file_size_bytes=8 * MIB,
    )
    asked = types.SimpleNamespace(
        cpu_time_seconds=999, memory_bytes=384 * MIB, max_file_descriptors=999,
    )
    effective = iso.effective_limits(asked, ceilings)
    assert (effective.cpu_time_seconds, effective.memory_bytes,
            effective.max_file_descriptors) == (20, 384 * MIB, 48)
    configured = tmp_path / "plugins.yaml"
    configured.write_text(
        "subprocess:\n"
        "  limit_ceilings:\n"
        "    cpu_time_seconds: 21\n"
        "    memory_bytes: 1\n"
        "    max_file_descriptors: 47\n"
        "    process_room: 100000\n"
        "    max_file_size_bytes: 9437184\n",
        encoding="utf-8",
    )
    read = iso.load_ceilings(configured)
    assert (read.cpu_time_seconds, read.max_file_descriptors, read.max_file_size_bytes) == (
        21, 47, 9 * MIB)
    assert read.memory_bytes >= 64 * MIB and read.process_room <= 8192
    plugin = pb._make_plugin(tmp_path, "pblimits", resource_limits={
        "cpu_time_seconds": 999, "memory_bytes": 2048 * MIB, "max_file_descriptors": 999,
    })
    manager = pb._manager(tmp_path, pb._posture(iso.MODE_DIRECT, strict=False), ceilings)
    loader = pb._loader().PluginLoader(subprocess_manager=manager)
    try:
        loader.load_plugin(plugin)
        hard = pb._proc_hard_limits(manager.get_process("pblimits").process.pid)
        assert hard["Max cpu time"] <= 20
        assert hard["Max address space"] <= 512 * MIB
        assert hard["Max open files"] <= 48
        assert hard["Max processes"] <= count + 96
        assert hard["Max file size"] <= 8 * MIB
        assert hard["Max core file size"] <= 0
    finally:
        manager.stop_all()


def test_pn17_status_network_answer_is_fail_secure_with_the_room():
    """PN17 -- EG1 word for word, its stand-in manager's configuration naming the room."""
    ctx = eg._load()
    try:
        mgr = eg._Manager()
        mgr.config.nproc_room = 8
        eg._wire(ctx, mgr)

        ctx.mod.EGRESS_AVAILABLE = False
        ctx.mod._eg = None
        response = ctx.mod.get_sandbox_status()
        assert response.network_allowed is False, (
            "an absent gate module must surface network as refused"
        )

        ctx.mod.EGRESS_AVAILABLE = True
        ctx.mod._eg = ctx.eg

        def broken():
            raise RuntimeError("gate unreadable")

        ctx.eg.network_allowed = broken
        response = ctx.mod.get_sandbox_status()
        assert response.network_allowed is False, (
            "an erroring gate must surface network as refused, never open"
        )

        ctx.eg.network_allowed = lambda: True
        response = ctx.mod.get_sandbox_status()
        assert response.network_allowed is True, (
            "only the live gate saying yes may surface network as allowed"
        )
    finally:
        ctx.restore()


def test_pn18_the_changelog_says_it():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    fixed = changelog.split("### Fixed\n\n", 1)[1].split("\n### ", 1)[0]
    entry = " ".join(next((e for e in fixed.split("\n- ") if "PN1-PN18" in e), "").split())
    for said in ("RLIMIT_NPROC", "process_room", "nproc_room", "not reserved", "max_processes", "limit_nproc",
                 "TasksMax", "cannot count the user's processes"):
        assert said in entry, (said, entry[:300])
    assert "PN1-PN18" not in fixed.split("\n- ", 1)[0], "the first Fixed entry stays the one OP7 pins"
