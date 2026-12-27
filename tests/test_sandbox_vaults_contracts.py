#!/usr/bin/env python3
"""The workspaces that last: real gocryptfs folders, a real manager, commands in the real bubblewrap.

  * SV1 -- a kept workspace put away keeps its files, takes no place, and opens again as it was;
  * SV2 -- nothing of it is readable on the disk: no name, no word, no label, no chat, no password;
  * SV3 -- another key, a sealed file changed, one put in another's place, and an id that is a path open nothing;
  * SV4 -- a process killed outright leaves nothing mounted, and its workspace opens again with its files;
  * SV5 -- deleting removes the password first; what is left opens with nothing and goes at the next start;
  * SV6 -- idle, or its place asked for, a kept workspace is put away; one attached or at work is not;
  * SV7 -- no plain file is ever written under a vault: without encryption, or when gocryptfs fails, none is made;
  * SV8 -- the baseline its review compares with is there after a restart, its approvals and its network are not;
  * SV9 -- a deleted conversation's workspace is deleted, open or saved; one only attached to it stays;
  * SV10 -- too little room refuses a copy, and ends a command that brings the disk there;
  * SV11 -- a chat finds its files again, whatever took its place meanwhile;
  * SV12 -- one process opens it at a time, and a start leaves another's open one alone;
  * SV13 -- another user neither sees it, opens it nor deletes it;
  * SV14 -- the emergency stop ends what runs in it and keeps its files;
  * SV15 -- closing never deletes files it does not see: its mount gone, a workspace is neither empty nor written in,
    and a chat opens it again;
  * SV16 -- code that shuts its own folder does not lock the reader out;
  * SV17 -- while one is being closed, neither another chat nor a deletion ends it;
  * SV18 -- opened from the page, it is still its chat's; ended by its chat, its files stay;
  * SV19 -- a deletion that fails is refused, and the workspace stays;
  * SV20 -- a workspace is seen only once its vault is in place;
  * SV21 -- the end of a plain workspace never deletes one that lasts, opened since under its id;
  * SV22 -- a vault whose names no longer decrypt looks empty, and is not deleted;
  * SV23 -- a gocryptfs that died is seen, and its workspace opened again with its files;
  * SV24 -- on a low disk, what the rest of the machine writes does not end a command that frees room;
  * SV25 -- an audit that cannot write keeps no workspace open, and a deletion that fails is said as such.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from opti_oignon import (
    emergency_stop,
    quick_sandbox,
    sandbox_manager,
    sandbox_vaults,
    sandbox_workspace,
)

pytestmark = pytest.mark.skipif(
    not (shutil.which("gocryptfs") and shutil.which("bwrap") and os.path.exists("/dev/fuse")),
    reason="needs gocryptfs, bubblewrap and FUSE")

KEY = bytes(range(32))

BUDGET_S = {
    "test_sv1_put_away_it_keeps_its_files_and_takes_no_place": 20.0,
    "test_sv2_nothing_of_it_is_readable_on_the_disk": 20.0,
    "test_sv3_another_key_or_a_changed_file_opens_nothing": 20.0,
    "test_sv4_a_killed_process_leaves_nothing_mounted_and_loses_nothing": 20.0,
    "test_sv5_deleting_takes_the_password_first": 20.0,
    "test_sv6_idle_or_asked_for_it_is_put_away_not_destroyed": 20.0,
    "test_sv7_no_plain_file_is_written_where_a_vault_should_be": 20.0,
    "test_sv8_its_baseline_lasts_and_its_approvals_do_not": 20.0,
    "test_sv9_a_deleted_conversation_leaves_no_workspace": 20.0,
    "test_sv10_the_disk_is_never_filled": 20.0,
    "test_sv11_a_chat_finds_its_files_again": 20.0,
    "test_sv12_one_process_at_a_time": 20.0,
    "test_sv13_another_user_has_no_hold_on_it": 20.0,
    "test_sv14_the_emergency_stop_keeps_its_files": 20.0,
    "test_sv15_closing_never_deletes_what_it_does_not_see": 20.0,
    "test_sv16_what_runs_in_it_cannot_lock_the_reader_out[000]": 20.0,
    "test_sv16_what_runs_in_it_cannot_lock_the_reader_out[300]": 20.0,
    "test_sv16_what_runs_in_it_cannot_lock_the_reader_out[555]": 20.0,
    "test_sv17_another_chat_never_ends_one_being_closed": 20.0,
    "test_sv18_opened_from_the_page_it_is_still_the_chats": 20.0,
    "test_sv19_a_deletion_that_fails_is_refused_and_keeps_all": 20.0,
    "test_sv20_a_workspace_is_seen_only_once_its_vault_is_there": 20.0,
    "test_sv21_the_end_of_a_plain_one_never_deletes_one_that_lasts": 20.0,
    "test_sv22_names_that_no_longer_decrypt_are_not_an_empty_vault": 20.0,
    "test_sv23_a_dead_gocryptfs_is_seen_and_opened_again": 20.0,
    "test_sv24_the_rest_of_the_machine_does_not_end_a_clean_up": 20.0,
    "test_sv25_an_audit_or_a_deletion_that_fails": 20.0,
}


@pytest.fixture
def world(tmp_path, monkeypatch, request):
    red = request.session.testsfailed
    held = {"key": KEY}
    monkeypatch.setattr(sandbox_vaults, "application_key", lambda: held["key"])
    made = []

    def manager(**settings):
        one = sandbox_manager.SandboxManager(sandbox_manager.SandboxConfig(
            workspace_base=str(tmp_path / "work"), vault_dir=str(tmp_path / "vaults"),
            **{"vault_free_floor_bytes": 1024**3, **settings}))
        made.append(one)
        return one

    yield types.SimpleNamespace(manager=manager, held=held, root=tmp_path / "vaults", work=tmp_path / "work")
    for one in made:
        one.put_away_all()
    left = [w for w, kind, _ in sandbox_vaults._mounts() if kind == "fuse.gocryptfs" and str(tmp_path) in w]
    for one in left:
        subprocess.run(["fusermount3", "-u", "-z", one], check=False)
    # A contract already red has said why; what it left is only cleaned.
    assert not left or request.session.testsfailed > red


def _put(session, name="secret-plan.txt", words="the red fox"):
    Path(session.workspace_path, name).write_text(words)


def _age(manager, sid, seconds):
    manager.get_session(sid).last_activity -= seconds


def test_sv1_put_away_it_keeps_its_files_and_takes_no_place(world):
    manager = world.manager()
    one = manager.create_kept(None, label="Garden")
    assert one.vault_id and os.path.ismount(one.workspace_path)
    ran = manager.execute_command(one.session_id, "echo hello > made.txt; mkdir d; echo x > d/y; cat made.txt")
    assert ran.stdout.strip() == "hello", (ran.stderr, ran.block_reason)
    assert manager.close_workspace(one.session_id)
    assert manager.get_session(one.session_id) is None and manager.active_session_count == 0
    assert not os.path.exists(one.workspace_path)
    [saved] = manager.vaults.saved()
    assert (saved["label"], saved["session_id"], saved["readable"]) == ("Garden", one.session_id, True)
    again = manager.reopen_workspace(saved["vault_id"])
    assert (again.session_id, again.label, again.created_at) == (one.session_id, "Garden", one.created_at)
    assert manager.execute_command(again.session_id, "cat made.txt d/y").stdout.split() == ["hello", "x"]
    assert manager.vaults.saved() == []
    # An empty one leaves nothing.
    empty = manager.create_kept(None)
    assert manager.close_workspace(empty.session_id) and manager.vaults.saved() == []


def test_sv2_nothing_of_it_is_readable_on_the_disk(world):
    manager = world.manager()
    one = manager.create_kept("chat-4242", label="Tax papers")
    _put(one)
    password = manager.vaults._unseal(one.vault_id, "key")
    manager.vaults.keep_baseline(one.vault_id, {"entries": {"secret-plan.txt": "h"}})
    manager.close_workspace(one.session_id)
    held = b"\0".join(str(p).encode() + b"\0" + (p.read_bytes() if p.is_file() else b"") for p in world.root.rglob("*"))
    for word in ("secret-plan", "red fox", "Tax papers", "chat-4242", password):
        assert word.encode() not in held, word
    assert len(password) == 64
    for folder in (world.root, *world.root.iterdir()):
        assert folder.stat().st_mode & 0o077 == 0


def test_sv3_another_key_or_a_changed_file_opens_nothing(world):
    manager = world.manager()
    assert sandbox_vaults._vault_env() == {"PATH": "/usr/bin:/bin:/usr/local/bin", "LANG": "C"}
    a, b = (manager.create_kept(None, label=name) for name in "ab")
    for one in (a, b):
        _put(one)
        manager.close_workspace(one.session_id)
    store, root = manager.vaults, world.root
    world.held["key"] = bytes(32)
    assert [one["readable"] for one in store.saved()] == [False, False]
    for call in (store.open, store.about):
        with pytest.raises(sandbox_vaults.VaultRefused):
            call(a.vault_id)
    world.held["key"] = KEY
    good = (root / a.vault_id / "key").read_bytes()
    for wrong in (good[:-1] + bytes([good[-1] ^ 1]), (root / b.vault_id / "key").read_bytes(),
                  (root / a.vault_id / "about").read_bytes(), b""):
        (root / a.vault_id / "key").write_bytes(wrong)
        with pytest.raises(sandbox_vaults.VaultRefused):
            store.open(a.vault_id)
    (root / a.vault_id / "key").write_bytes(good)
    assert store.open(a.vault_id)
    store.close(a.vault_id)
    for path in ("v-../../etc", "../x", "v-", "", "v-" + "g" * 32):
        for call in (store.open, store.delete, store.about):
            with pytest.raises(sandbox_vaults.VaultRefused):
                call(path)


_KILLED = """
import os, sys, time
from opti_oignon import sandbox_manager, sandbox_vaults
sandbox_vaults.application_key = lambda: bytes(range(32))
m = sandbox_manager.SandboxManager(sandbox_manager.SandboxConfig(
    workspace_base=sys.argv[1], vault_dir=sys.argv[2], vault_free_floor_bytes=1024**3))
one = m.create_kept("chat-1")
open(os.path.join(one.workspace_path, "kept.txt"), "w").write("still here")
print(one.workspace_path, flush=True)
time.sleep(60)
"""


def _other_process(world):
    root = str(Path(sandbox_vaults.__file__).resolve().parents[1])
    child = subprocess.Popen([sys.executable, "-c", textwrap.dedent(_KILLED), str(world.work), str(world.root)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=root,
                             env={**os.environ, "PYTHONPATH": root})
    where = child.stdout.readline().strip()
    assert where, child.communicate()[1][-800:]
    return child, where


def test_sv4_a_killed_process_leaves_nothing_mounted_and_loses_nothing(world):
    child, where = _other_process(world)
    assert os.path.ismount(where)
    child.send_signal(signal.SIGKILL)
    child.wait()
    end = time.time() + 10
    while os.path.ismount(where) and time.time() < end:
        time.sleep(0.05)
    assert not os.path.ismount(where), "its files stayed open after its death"
    manager = world.manager()
    again = manager.create_kept("chat-1")
    assert Path(again.workspace_path, "kept.txt").read_text() == "still here"


def test_sv5_deleting_takes_the_password_first(world, monkeypatch):
    manager = world.manager()
    one = manager.create_kept(None)
    _put(one)
    assert manager.destroy_sandbox(one.session_id)
    assert list(world.root.iterdir()) == [] and not os.path.exists(one.workspace_path)
    two = manager.create_kept(None)
    _put(two)
    manager.close_workspace(two.session_id)
    order = []
    monkeypatch.setattr(manager.vaults, "_remove_tree",
                        lambda path: order.append(os.path.exists(os.path.join(path, "key"))) or False)
    assert manager.delete_saved(two.vault_id) is False and order == [False]
    assert manager.vaults.saved() == [] and len(list(world.root.iterdir())) == 1
    world.manager()
    assert list(world.root.iterdir()) == []


def test_sv6_idle_or_asked_for_it_is_put_away_not_destroyed(world):
    manager = world.manager(max_concurrent_sessions=2, idle_ttl_seconds=600)
    a, b = manager.create_kept(None, label="a"), manager.create_kept(None, label="b")
    for one in (a, b):
        _put(one)
    with pytest.raises(ValueError):
        manager.create_kept(None)  # both worked a moment ago
    _age(manager, a.session_id, 300)
    _age(manager, b.session_id, 200)
    manager.set_binding(a.session_id, "chat")
    _age(manager, a.session_id, 300)
    c = manager.create_kept(None, label="c")
    assert manager.get_session(a.session_id), "an attached one was put away"
    assert [v["label"] for v in manager.vaults.saved()] == ["b"]
    _put(c)
    _age(manager, c.session_id, 700)
    with manager.in_use(c.session_id):
        _age(manager, c.session_id, 700)
        manager.list_sessions()
        assert manager.get_session(c.session_id)
        with pytest.raises(ValueError):
            manager.close_workspace(c.session_id)
    manager.list_sessions()
    assert sorted(v["label"] for v in manager.vaults.saved()) == ["b", "c"]


def test_sv7_no_plain_file_is_written_where_a_vault_should_be(world, monkeypatch):
    world.held["key"] = None
    manager = world.manager()
    plain = manager.create_kept(None)
    assert plain.vault_id is None and not world.root.exists()
    world.held["key"] = KEY
    run = sandbox_vaults.VaultStore._run
    monkeypatch.setattr(sandbox_vaults.VaultStore, "_run",
                        lambda self, argv, secret=None: 0 if "-nosyslog" in argv else run(self, argv, secret))
    with pytest.raises(sandbox_vaults.VaultRefused):
        manager.create_kept(None)  # gocryptfs said yes and mounted nothing
    assert manager.active_session_count == 1 and list(world.root.iterdir()) == []
    monkeypatch.undo()
    monkeypatch.setattr(sandbox_vaults, "application_key", lambda: KEY)
    # The folder under an open vault takes no file, should the vault go from over it.
    one = manager.create_kept(None)
    subprocess.run(["fusermount3", "-u", "-z", one.workspace_path], check=True)
    with pytest.raises(OSError):
        _put(one)


def test_sv8_its_baseline_lasts_and_its_approvals_do_not(world, monkeypatch):
    first = world.manager()
    monkeypatch.setattr(sandbox_workspace, "_default_sandbox_manager", first)
    one = first.create_kept(None)
    _put(one)
    sandbox_workspace.get_workspace_manifests().record(
        one.session_id, {"src/a.txt": "h1"}, cloned_root="/home/x/src", cloned_mount="src", workspace=one.workspace_path)
    one.network_enabled = True
    one.approved_paths.add("secret-plan.txt")
    first.close_workspace(one.session_id)
    sandbox_workspace.reset_workspace_manifests()
    sandbox_workspace.reset_workspace_bindings()
    second = world.manager()
    monkeypatch.setattr(sandbox_workspace, "_default_sandbox_manager", second)
    second.on_reopened = sandbox_workspace._reopened
    again = second.reopen_workspace(one.vault_id)
    held = sandbox_workspace.get_workspace_manifests()
    assert held.get_manifest(again.session_id, again.workspace_path) == {"src/a.txt": "h1"}
    assert held.get_cloned_root(again.session_id, again.workspace_path) == "/home/x/src"
    assert held.get_cloned_mount(again.session_id, again.workspace_path) == "src"
    assert not again.network_enabled and not again.approved_paths
    # Attached to a chat, it is again when it comes back.
    sandbox_workspace.get_workspace_bindings().bind("chat-9", again.session_id)
    second.close_workspace(again.session_id)
    assert second.saved_bound_to("chat-9") == one.vault_id
    pool = quick_sandbox.QuickSandboxManager(second, quick_sandbox.QuickSandboxConfig(enabled=True))
    assert pool.get_or_create_session("chat-9").bound_sandbox_id == again.session_id
    assert sandbox_workspace.get_workspace_bindings().get_sandbox_for("chat-9") == again.session_id


def test_sv9_a_deleted_conversation_leaves_no_workspace(world, monkeypatch):
    manager = world.manager()
    monkeypatch.setattr(sandbox_manager, "sandbox_manager", manager)
    opened, saved, other = (manager.create_kept(name) for name in ("chat-open", "chat-saved", "chat-other"))
    mine = manager.create_kept(None, label="mine")
    for one in (opened, saved, other, mine):
        _put(one)
    manager.set_binding(mine.session_id, "chat-saved")
    for one in (saved, other, mine):
        manager.close_workspace(one.session_id)
    for chat in ("chat-open", "chat-saved"):
        sandbox_vaults.forget_conversation(chat)
    left = {v["session_id"]: v["conversation_id"] for v in manager.vaults.saved()}
    assert left == {"chat-other": None, mine.session_id: None} and manager.active_session_count == 0
    with pytest.raises(RuntimeError):
        manager.create_kept("chat-open")  # a turn still on its way
    sandbox_vaults.unforget_conversation("chat-open")
    assert manager.create_kept("chat-open").vault_id
    sandbox_vaults.forget_conversation(None)
    assert [v["label"] for v in manager.vaults.saved()] == ["mine"]


def test_sv10_the_disk_is_never_filled(world, monkeypatch, tmp_path):
    manager = world.manager(
        vault_limit_bytes=3 * 1024**2, disk_soft_limit_bytes=1024**2, host_share_roots=[str(tmp_path)])
    one = manager.create_kept(None)
    # A plain workspace's quota is not its own: a larger folder goes in, one past the room does not.
    for name, size in (("fits", 2 * 1024**2), ("large", 4 * 1024**2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "f.bin").write_bytes(b"x" * size)
    manager.clone_directory(one.session_id, str(tmp_path / "fits"))
    with pytest.raises(sandbox_manager.WorkspaceQuotaExceeded):
        manager.clone_directory(one.session_id, str(tmp_path / "large"))
    shutil.rmtree(Path(one.workspace_path, "fits"))
    manager._check_disk_quota(one.session_id, one.workspace_path, 1024**2)
    with pytest.raises(sandbox_manager.WorkspaceQuotaExceeded):
        manager._check_disk_quota(one.session_id, one.workspace_path, 4 * 1024**2)
    # The limit is on what commands write too, and what is over it can still be removed.
    started = time.time()
    ran = manager.execute_command(one.session_id, "head -c 9000000 /dev/zero > big; sleep 20")
    assert ran.stopped == "disk" and "too little room" in ran.stderr and time.time() - started < 9
    ran = manager.execute_command(one.session_id, "sleep 1.6; rm big; echo freed")
    assert ran.stdout.strip() == "freed" and ran.stopped == ""
    left = iter([9 * 1024**3] * 2)
    monkeypatch.setattr(manager.vaults, "free_bytes", lambda: next(left, 1024**2))
    started = time.time()
    ran = manager.execute_command(one.session_id, "sleep 20")
    assert ran.stopped == "disk" and time.time() - started < 8


def test_sv11_a_chat_finds_its_files_again(world):
    manager = world.manager()
    pool = quick_sandbox.QuickSandboxManager(
        manager, quick_sandbox.QuickSandboxConfig(enabled=True, max_concurrent_quick_sessions=1))
    first = pool.get_or_create_session("chat-a")
    first.begin_turn()
    assert "notes.txt" in first.handle_write_file("notes.txt", "blue")
    first.end_turn()
    pool.get_or_create_session("chat-b")
    assert manager.get_session("chat-a") is None, "its place was not given"
    pool.get_session("chat-b").begin_turn()
    pool.get_session("chat-b").end_turn()
    back = pool.get_or_create_session("chat-a")
    assert back.files_created == ["notes.txt"], "known before the first tool"
    assert "blue" in back.handle_read_file("notes.txt")


def test_sv12_one_process_at_a_time(world):
    child, where = _other_process(world)
    try:
        manager = world.manager()  # its start leaves the other's alone
        assert os.path.ismount(where)
        [seen] = manager.vaults.saved()
        for call in (manager.reopen_workspace, manager.delete_saved):
            with pytest.raises(RuntimeError):
                call(seen["vault_id"])
        assert Path(where, "kept.txt").read_text() == "still here" and manager.active_session_count == 0
    finally:
        child.kill()
        child.wait()
    end = time.time() + 10
    while os.path.ismount(where) and time.time() < end:
        time.sleep(0.05)


def test_sv13_another_user_has_no_hold_on_it(world, monkeypatch):
    from fastapi import HTTPException

    from opti_oignon.api import routes_sandbox as routes

    manager = world.manager()
    monkeypatch.setattr(routes, "sandbox_manager", manager)
    monkeypatch.setattr(routes, "_current_uid", lambda user: user["id"])
    ana, bo = {"id": "ana"}, {"id": "bo"}
    one = manager.create_kept(None, label="hers", owner_user_id="ana")
    _put(one)
    with pytest.raises(HTTPException) as refused:
        routes.save_workspace(one.session_id, current_user=bo)
    assert refused.value.status_code == 403
    assert routes.save_workspace(one.session_id, current_user=ana).destroyed
    assert routes.list_saved_workspaces(current_user=bo) == []
    [seen] = routes.list_saved_workspaces(current_user=ana)
    assert seen.label == "hers" and seen.size > 0
    for call in (routes.open_saved_workspace, routes.delete_saved_workspace):
        with pytest.raises(HTTPException) as refused:
            call(one.vault_id, current_user=bo)
        assert refused.value.status_code == 404
    with pytest.raises(PermissionError):
        manager.reopen_workspace(one.vault_id, "bo")
    assert routes.open_saved_workspace(one.vault_id, current_user=ana).session_id == one.session_id
    manager.close_workspace(one.session_id)
    assert routes.delete_saved_workspace(one.vault_id, current_user=ana).destroyed and manager.vaults.saved() == []


def test_sv14_the_emergency_stop_keeps_its_files(world, monkeypatch):
    manager = world.manager()
    monkeypatch.setattr(emergency_stop, "_resolve_sandbox_manager", lambda: manager)
    one, plain = manager.create_kept(None, label="kept"), manager.create_sandbox("plain")
    _put(one)
    child = subprocess.Popen(["sleep", "30"], cwd=one.workspace_path, start_new_session=True)
    manager._running_procs[one.session_id] = {child}
    said = emergency_stop._step_destroy_sandboxes()
    assert said == {"destroyed": [plain.session_id], "kept": [one.session_id]}
    assert child.wait(5) == -signal.SIGKILL and manager.active_session_count == 0
    assert [v["label"] for v in manager.vaults.saved()] == ["kept"]


def _lose_the_mount(session):
    end = time.time() + 5  # what a command just left may hold it a moment
    while subprocess.run(["fusermount3", "-u", session.workspace_path], check=False).returncode and time.time() < end:
        time.sleep(0.05)
    assert not os.path.ismount(session.workspace_path)


def test_sv15_closing_never_deletes_what_it_does_not_see(world, monkeypatch):
    manager = world.manager(idle_ttl_seconds=600)
    names = ("shutdown", "sweep", "all", "chat")
    held = {name: manager.create_kept(name) for name in names}
    for one in held.values():
        _put(one)
    # Its mount gone from under it, a workspace looks empty.
    _lose_the_mount(held["sweep"])
    _age(manager, "sweep", 700)
    manager.list_sessions()
    _lose_the_mount(held["chat"])
    ran = None
    with pytest.raises(ValueError):
        ran = manager.execute_command("chat", "chmod 700 /workspace; echo clear > /workspace/p.txt")
    assert ran is None and os.listdir(held["chat"].workspace_path) == []
    with pytest.raises(ValueError), manager.in_use("chat"):
        pass
    pool = quick_sandbox.QuickSandboxManager(manager, quick_sandbox.QuickSandboxConfig(enabled=True))
    assert "red fox" in pool.get_or_create_session("chat").handle_read_file("secret-plan.txt"), "a chat did not mend"
    turn = pool.get_or_create_session("chat")
    _lose_the_mount(manager.get_session("chat"))
    assert "red fox" in turn.handle_read_file("secret-plan.txt"), "nor in the middle of a turn"
    _lose_the_mount(held["shutdown"])
    monkeypatch.setattr(manager.vaults, "close", lambda *a, **k: (_ for _ in ()).throw(OSError(24, "too many files")))
    manager.cleanup_all()
    monkeypatch.undo()
    monkeypatch.setattr(sandbox_vaults, "application_key", lambda: KEY)
    # What could not be closed is still open, not stuck; then it closes.
    assert manager.get_session("all").active and manager.close_workspace("all")
    manager.put_away_all()
    assert sorted(v["session_id"] for v in manager.vaults.saved()) == sorted(names)
    for name in names:
        assert Path(manager.create_kept(name).workspace_path, "secret-plan.txt").read_text() == "the red fox"
    for one in manager.vaults._mounted_at(manager.get_session("chat").vault_id):
        assert "/vault-" in one


@pytest.mark.parametrize("mode", ["000", "300", "555"])
def test_sv16_what_runs_in_it_cannot_lock_the_reader_out(world, mode):
    manager = world.manager()
    one = manager.create_kept(None)
    _put(one)
    manager.execute_command(one.session_id, f"chmod {mode} /workspace")
    manager.close_workspace(one.session_id)
    again = manager.reopen_workspace(one.vault_id)
    assert Path(again.workspace_path, "secret-plan.txt").read_text() == "the red fox"


def test_sv17_another_chat_never_ends_one_being_closed(world, monkeypatch):
    manager = world.manager()
    pool = quick_sandbox.QuickSandboxManager(
        manager, quick_sandbox.QuickSandboxConfig(enabled=True, max_concurrent_quick_sessions=1))
    turn = pool.get_or_create_session("chat-a")
    turn.begin_turn()
    turn.handle_write_file("notes.txt", "blue")
    turn.end_turn()
    closing, go_on, close = threading.Event(), threading.Event(), manager.vaults.close

    def slow(*args, **kwargs):
        closing.set()
        assert go_on.wait(5)
        return close(*args, **kwargs)

    monkeypatch.setattr(manager.vaults, "close", slow)
    first = threading.Thread(target=manager.close_workspace, args=("chat-a",))
    first.start()
    assert closing.wait(5)
    second = threading.Thread(target=pool.get_or_create_session, args=("chat-b",))
    second.start()
    # A deletion asked meanwhile waits for the closing, and finds nothing open.
    said = []
    third = threading.Thread(target=lambda: said.append(manager.destroy_sandbox("chat-a")))
    third.start()
    time.sleep(0.2)
    go_on.set()
    for one in (first, second, third):
        one.join(10)
    assert said == [False] and [v["session_id"] for v in manager.vaults.saved()] == ["chat-a"]


def test_sv18_opened_from_the_page_it_is_still_the_chats(world):
    manager = world.manager()
    _put(manager.create_kept("chat-a"))
    manager.close_workspace("chat-a")
    [saved] = manager.vaults.saved()
    opened = manager.reopen_workspace(saved["vault_id"])
    with pytest.raises(ValueError):
        manager.reopen_workspace(saved["vault_id"])
    pool = quick_sandbox.QuickSandboxManager(manager, quick_sandbox.QuickSandboxConfig(enabled=True))
    assert "red fox" in pool.get_or_create_session("chat-a").handle_read_file("secret-plan.txt")
    assert manager.create_kept("chat-a") is opened
    # Ended by its chat, its files stay.
    assert pool.destroy_session("chat-a") and [v["session_id"] for v in manager.vaults.saved()] == ["chat-a"]


def test_sv19_a_deletion_that_fails_is_refused_and_keeps_all(world, monkeypatch):
    manager = world.manager()
    monkeypatch.setattr(sandbox_manager, "sandbox_manager", manager)
    _put(manager.create_kept("chat-a"))

    def busy(*_a, **_k):
        raise sandbox_vaults.VaultRefused("busy")

    monkeypatch.setattr(manager.vaults, "_let_go", busy)
    with pytest.raises(RuntimeError):
        sandbox_vaults.forget_conversation("chat-a")
    monkeypatch.undo()
    monkeypatch.setattr(sandbox_vaults, "application_key", lambda: KEY)
    assert Path(manager.get_session("chat-a").workspace_path, "secret-plan.txt").read_text() == "the red fox"
    assert manager.create_kept("chat-a").session_id == "chat-a", "the conversation stays, and works"
    # Its files go last: no store that can refuse is asked after them.
    from opti_oignon import conversation
    assert [store for store, _, _, words in conversation._FORGETTERS if words][-1] == "saved workspaces"


def test_sv20_a_workspace_is_seen_only_once_its_vault_is_there(world, monkeypatch):
    manager = world.manager(max_concurrent_sessions=1)
    seen = []
    for name in ("create", "open"):
        real = getattr(manager.vaults, name)

        def watched(*args, _real=real):
            seen.append(list(manager._sessions))
            try:
                return _real(*args)
            finally:
                seen.append(list(manager._sessions))

        monkeypatch.setattr(manager.vaults, name, watched)
    one = manager.create_kept("chat-a")
    _put(one)
    with pytest.raises(ValueError):
        manager.create_kept("chat-b")
    manager.close_workspace("chat-a")
    manager.create_kept("chat-a")
    assert seen == [[]] * 4 and len(list(world.root.iterdir())) == 1
    assert [p.name for p in world.work.iterdir() if p.name.startswith("sandbox-")] == []


def test_sv21_the_end_of_a_plain_one_never_deletes_one_that_lasts(world):
    manager = world.manager(idle_ttl_seconds=600)
    _put(manager.create_kept("c1"))
    manager.close_workspace("c1")
    pool = quick_sandbox.QuickSandboxManager(manager, quick_sandbox.QuickSandboxConfig(enabled=True))
    world.held["key"] = None  # unreadable for a while: the chat gets a plain folder
    pool.get_or_create_session("c1").handle_write_file("a.txt", "a")
    plain = manager.get_session("c1")
    assert plain.vault_id is None and manager.destroy_sandbox("c1")
    world.held["key"] = KEY
    [saved] = manager.vaults.saved()
    manager.reopen_workspace(saved["vault_id"])
    pool.destroy_session("c1")
    assert manager.end_plain(plain) is False
    manager.cleanup_all()
    assert [v["session_id"] for v in manager.vaults.saved()] == ["c1"]


def test_sv22_names_that_no_longer_decrypt_are_not_an_empty_vault(world):
    manager = world.manager()
    one = manager.create_kept("c1")
    _put(one)
    manager.close_workspace("c1")
    names = world.root / one.vault_id / "files" / "gocryptfs.diriv"
    before = names.read_bytes()
    names.chmod(0o600)
    names.write_bytes(bytes(range(16)))
    assert os.listdir(manager.create_kept("c1").workspace_path) == []
    manager.close_workspace("c1")
    names.write_bytes(before)
    assert Path(manager.create_kept("c1").workspace_path, "secret-plan.txt").read_text() == "the red fox"


def test_sv23_a_dead_gocryptfs_is_seen_and_opened_again(world):
    manager = world.manager()
    one = manager.create_kept("c1")
    _put(one)
    killed = 0
    for entry in Path("/proc").iterdir():
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0") if entry.name.isdigit() else [b""]
        except OSError:
            continue
        if argv[0].endswith(b"gocryptfs") and one.workspace_path.encode() in argv:
            os.kill(int(entry.name), signal.SIGKILL)
            killed += 1
    assert killed
    end = time.time() + 5
    while os.path.isdir(one.workspace_path) and time.time() < end:
        time.sleep(0.05)
    again = manager.create_kept("c1")
    assert manager.execute_command("c1", "cat secret-plan.txt").stdout == "the red fox" and again is not one


def test_sv24_the_rest_of_the_machine_does_not_end_a_clean_up(world, monkeypatch):
    manager = world.manager()
    _put(manager.create_kept("c1"))
    vaults, started = manager.vaults, time.time()
    low = vaults.free_floor_bytes - 1024**2
    monkeypatch.setattr(vaults, "free_bytes", lambda: low - (4096 if time.time() - started > 0.6 else 0))
    ran = manager.execute_command("c1", "sleep 1.8; rm secret-plan.txt; echo done")
    assert ran.stdout.strip() == "done", ran.stderr


def test_sv25_an_audit_or_a_deletion_that_fails(world, monkeypatch):
    manager = world.manager()
    for name in ("c1", "c2"):
        _put(manager.create_kept(name))

    def full(*_a, **_k):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as for_now:
        for_now.setattr(manager._audit, "log_approval", full)
        manager.put_away_all()
    assert manager.active_session_count == 0 and len(manager.vaults.saved()) == 2
    from fastapi import HTTPException

    from opti_oignon.api import routes_sandbox

    manager.create_kept("c1")
    monkeypatch.setattr(routes_sandbox, "sandbox_manager", manager)
    monkeypatch.setattr(manager.vaults, "delete", lambda _id: (_ for _ in ()).throw(sandbox_vaults.VaultRefused("busy")))
    with pytest.raises(HTTPException) as said:
        asyncio.run(_answer(routes_sandbox.destroy_sandbox, "c1"))
    assert said.value.status_code == 409 and manager.get_session("c1").active


async def _answer(route, session_id):
    out = route(session_id, current_user={"id": "local"})
    return await out if asyncio.iscoroutine(out) else out
