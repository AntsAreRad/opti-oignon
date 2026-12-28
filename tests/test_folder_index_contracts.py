#!/usr/bin/env python3
"""Contracts for the folder of a workspace in the Mycelium (``/index`` in ``oo code``).

  * FI1 -- asked for, the files the copy was made of are indexed, and a run over a copy of that folder searches them;
    what was left out of the copy, a secret's name and a private key never enter the store.
  * FI2 -- a later pass follows the folder: a changed file is read again, one no longer copied leaves the store.
  * FI3 -- an index the owner made by the route stays as it is: said as theirs, never doubled, changed nor removed.
  * FI4 -- one pass at a time for a folder; one that fails is said, keeps nothing, and the next is not held back; the
    index is removed when asked, never under a pass.
  * FI5 -- the routes serve the workspace's owner alone, and only a workspace copied from a folder.
  * FI7 -- an index holds only what was copied, to the byte: a file sent to the workspace, one changed since or a
    folder put in the other's place brings nothing in, and a copy left with nothing to read leaves no index.
  * FI8 -- a run never reads through another copy's index what its own copy left out.
  * FI6 -- the words can be searched before any model is asked; vectors that wait are said, and lose nothing.

Local-only (the public distribution ships no tests).
"""

import hashlib
import importlib
import os
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from opti_oignon.api import routes_sandbox as S

BUDGET_S = {
    "test_fi1_what_was_copied_is_searched_and_nothing_else": 10.0,
    "test_fi2_the_index_follows_the_folder": 10.0,
    "test_fi3_the_owners_own_index_stays": 10.0,
    "test_fi4_one_pass_at_a_time_and_a_failure_is_said": 10.0,
    "test_fi5_its_owner_alone_and_only_a_copy": 5.0,
    "test_fi7_only_what_was_copied_to_the_byte": 10.0,
    "test_fi8_never_through_another_copys_index": 10.0,
    "test_fi6_words_first_and_vectors_that_wait": 10.0,
}
ME = {"sub": "local"}


class _Share:
    """The folders that may be read: every one, until it is withdrawn."""

    withdrawn = False

    def __call__(self, path):
        if self.withdrawn:
            raise PermissionError("not shared")
        return os.path.realpath(path)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A folder, a copy of it as the routes record one, the real place and store in a folder of the test."""
    from opti_oignon import sandbox_workspace
    from opti_oignon.mycelium import folders, tool, vectors
    from opti_oignon.mycelium import store as store_mod

    monkeypatch.setattr(importlib.import_module("opti_oignon.config"), "DATA_DIR", tmp_path / "data")

    def plain(path, read_only=False):
        return sqlite3.connect(f"file:{path}?mode={'ro' if read_only else 'rwc'}", uri=True, check_same_thread=False, timeout=2.0)

    monkeypatch.setattr(store_mod, "_safe_connect", plain)
    monkeypatch.setattr(vectors, "_governor", lambda: None)
    asked = []
    monkeypatch.setattr(vectors, "_registry", lambda: asked.append(1) or (_ for _ in ()).throw(RuntimeError("no engine here")))
    monkeypatch.setattr(folders, "_now", {})
    folder, work = tmp_path / "My Project", tmp_path / "work"
    folder.mkdir()
    work.mkdir()
    (folder / "src").mkdir()
    (folder / "src/onion.py").write_text("def peel(layer):\n    return 'zanzibar' + layer\n")
    (folder / "notes.md").write_text("# Notes\n\nThe quokka sleeps under the shed.\n")
    kept = sandbox_workspace.WorkspaceManifests()
    monkeypatch.setattr(sandbox_workspace, "get_workspace_manifests", lambda: kept)
    session = SimpleNamespace(owner_user_id="local", active=True, workspace_path=str(work), vault_id=None)
    monkeypatch.setattr(S, "SANDBOX_AVAILABLE", True)
    monkeypatch.setattr(S, "sandbox_manager", SimpleNamespace(
        get_session=lambda sid: session if sid == "s1" else None, resolve_share_target=lambda path: shared(path)))
    shared = _Share()

    def copied(*paths, root=folder):
        kept.drop("s1")
        digest = {path: hashlib.sha256((folder / path).read_bytes()).hexdigest() for path in paths}
        kept.record("s1", {f"My Project/{path}": one for path, one in digest.items()}, cloned_root=str(root), cloned_mount="My Project",
                    workspace=str(work))

    def ended():
        until = time.monotonic() + 8
        while folders.state(folder)["state"] == "working":
            assert time.monotonic() < until, "the pass does not end"
            time.sleep(0.01)
        return S.read_folder_index("s1", ME)

    def found(words):
        box = SimpleNamespace(session_id="s1", sandbox_manager=SimpleNamespace(get_workspace_path=lambda _sid: str(work)))
        return tool.make_handler(box)({"query": words})

    copied("src/onion.py", "notes.md")
    return SimpleNamespace(folder=folder, copied=copied, ended=ended, found=found, folders=folders, session=session, kept=kept, work=work, shared=shared, asked=asked,
                           place=importlib.import_module("opti_oignon.mycelium.place"), tool=tool)


def test_fi1_what_was_copied_is_searched_and_nothing_else(here):
    (here.folder / "left_out.md").write_text("The axolotl is not to be read.\n")
    (here.folder / ".env").write_text("TOKEN=pangolin\n")
    (here.folder / "key.txt").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n" + "okapi" * 14 + "\n-----END OPENSSH PRIVATE KEY-----\n")
    here.copied("src/onion.py", "notes.md", ".env", "key.txt")
    assert S.read_folder_index("s1", ME)["state"] == "none"
    assert "/index" in here.found("zanzibar"), "how to have an index is not said"
    assert S.index_folder("s1", ME)["state"] == "working"
    said = here.ended()
    assert said["state"] == "ready" and said["corpus"].startswith("code_my-project_") and said["at"], said
    assert "src/onion.py" in here.found("zanzibar") and "notes.md" in here.found("quokka")
    held = here.place.path_for(said["corpus"]).read_bytes()
    for word in (b"axolotl", b"pangolin", b"okapi"):
        assert word not in held, word


def test_fi2_the_index_follows_the_folder(here):
    S.index_folder("s1", ME)
    assert here.ended()["files"] == 2
    (here.folder / "notes.md").write_text("# Notes\n\nThe wombat took its place.\n")
    here.copied("notes.md")
    S.index_folder("s1", ME)
    said = here.ended()
    assert said["state"] == "ready" and said["files"] == 1, said
    assert "wombat" in here.found("wombat")
    held = here.place.path_for(said["corpus"]).read_bytes()
    assert b"quokka" not in held and b"zanzibar" not in held, "a word that left the folder stays in the store"
    store = here.place.open_to_read(said["corpus"])
    assert not store.meta("rewrite"), "the store still owes the rewrite that takes them out of its pages"
    store.close()


def test_fi3_the_owners_own_index_stays(here):
    from opti_oignon.mycelium import route

    assert route.index("mine", str(here.folder), vectors=False) == 0
    before = here.place.path_for("mine").read_bytes()
    assert S.read_folder_index("s1", ME)["state"] == "yours"
    said = S.index_folder("s1", ME)
    assert said["state"] == "yours" and said["corpus"] == "mine" and said["files"] == 2, said
    assert S.forget_folder_index("s1", ME)["forgotten"] is False
    assert here.place.corpora() == ["mine"] and here.place.path_for("mine").read_bytes() == before
    assert "src/onion.py" in here.found("zanzibar")
    # Kept secret, it is theirs all the same: said so, searched by no run, and nothing is made beside it.
    here.place.remove_store("mine")
    assert route.index("hidden", str(here.folder), sensitivity="secret", vectors=False) == 0
    assert S.index_folder("s1", ME)["state"] == "yours" and "secret" in S.read_folder_index("s1", ME)["said"]
    assert here.place.corpora() == ["hidden"] and "onion.py" not in here.found("zanzibar")
    # A store that cannot be read may be the one: nothing is made while it is so.
    here.place.path_for("hidden").write_bytes(b"no store at all" * 400)
    said = S.index_folder("s1", ME)
    assert said["state"] == "failed" and "hidden" in said["said"] and here.place.corpora() == ["hidden"], said


def test_fi4_one_pass_at_a_time_and_a_failure_is_said(here, monkeypatch):
    real, gate, begun = here.folders.index, threading.Event(), []

    def held(*args):
        begun.append(1)
        assert gate.wait(8)
        return real(*args)

    monkeypatch.setattr(here.folders, "index", held)
    assert [S.index_folder("s1", ME)["state"] for _ in range(3)] == ["working"] * 3
    with pytest.raises(HTTPException) as refused:
        S.forget_folder_index("s1", ME)
    assert refused.value.status_code == 409
    gate.set()
    assert here.ended()["state"] == "ready" and len(begun) == 1, "two passes over one folder"
    assert S.forget_folder_index("s1", ME) == {"forgotten": True, "corpus": here.folders.corpus_of(here.folder), "state": "none", "said": ""}
    assert here.place.corpora() == [] and "/index" in here.found("zanzibar")
    assert S.forget_folder_index("s1", ME)["forgotten"] is False
    # Nothing it reads, then a fault of the pass itself: said by its kind, never by what it read.
    monkeypatch.setattr(here.folders, "index", real)
    (here.folder / "photo.png").write_bytes(b"\x89PNG")
    here.copied("photo.png")
    S.index_folder("s1", ME)
    said = here.ended()
    assert said["state"] == "failed" and "no file" in said["said"] and here.place.corpora() == [], said

    def broken(*_args):
        raise ValueError("quokka")

    here.copied("notes.md")
    monkeypatch.setattr(here.folders, "index", broken)
    S.index_folder("s1", ME)
    said = here.ended()
    assert said["state"] == "failed" and "ValueError" in said["said"] and "quokka" not in said["said"], said
    monkeypatch.setattr(here.folders, "index", real)
    S.index_folder("s1", ME)
    assert here.ended()["state"] == "ready"
    # One that fails after another that did not: the index there is still one, and what went wrong is said with it.
    monkeypatch.setattr(here.folders, "index", broken)
    S.index_folder("s1", ME)
    said = here.ended()
    assert said["state"] == "ready" and "ValueError" in said["said"] and "wombat" not in here.found("quokka"), said
    # A thread the system does not give: said, and nothing is held back by it.
    monkeypatch.setattr(here.folders, "index", real)

    class Refused(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    with monkeypatch.context() as at:
        at.setattr(here.folders.threading, "Thread", Refused)
        assert "could not be started" in S.index_folder("s1", ME)["said"]
    S.index_folder("s1", ME)
    assert here.ended()["state"] == "ready" and "started" not in here.ended()["said"]


def test_fi5_its_owner_alone_and_only_a_copy(here):
    every = (S.read_folder_index, S.index_folder, S.forget_folder_index)
    for sid, owner, status in (("s2", "local", 404), ("s1", "another", 403)):
        here.session.owner_user_id = owner
        for asked in every:
            with pytest.raises(HTTPException) as refused:
                asked(sid, ME)
            assert refused.value.status_code == status
    here.session.owner_user_id = "local"
    here.copied("notes.md", root="")
    for asked in every:
        with pytest.raises(HTTPException) as refused:
            asked("s1", ME)
        assert refused.value.status_code == 409
    assert here.place.corpora() == [] and here.folders._now == {}
    # The folder of the program's own data is never read.
    from opti_oignon.config import DATA_DIR
    data = DATA_DIR / "inner"
    data.mkdir(parents=True)
    (data / "notes.md").write_text("The quokka.\n")
    with pytest.raises(here.folders.StoreError, match="never indexed"):
        here.folders.index("code_x", data, {"notes.md": hashlib.sha256(b"The quokka.\n").hexdigest()})
    # Two folders of one name have an index each, and the files of a copy are named from their folder.
    assert here.folders.corpus_of("/a/oo") != here.folders.corpus_of("/b/oo")
    assert here.folders.files_of({"oo/a.py": "", "oo/b/c.py": "", "other/a.py": "", "oops/a.py": ""}, "oo") == {"a.py": "", "b/c.py": ""}
    assert here.folders.files_of({"a.py": ""}, "") == here.folders.files_of({"a.py": ""}, ".") == {"a.py": ""}


def test_fi6_words_first_and_vectors_that_wait(here, monkeypatch):
    gate, seen = threading.Event(), []

    def slow(*_args):
        seen.append(S.read_folder_index("s1", ME))
        assert gate.wait(8)
        return ["its search by meaning waits"]

    monkeypatch.setattr(here.folders, "_vectors", slow)
    S.index_folder("s1", ME)
    until = time.monotonic() + 8
    while not seen and time.monotonic() < until:
        time.sleep(0.01)
    assert seen and seen[0]["state"] == "working" and "words can be searched" in seen[0]["said"], seen
    assert "src/onion.py" in here.found("zanzibar"), "the words wait for the vectors"
    gate.set()
    said = here.ended()
    assert said["state"] == "ready" and "waits" in said["said"], said


def test_fi7_only_what_was_copied_to_the_byte(here):
    (here.folder / "left_out.md").write_text("The axolotl is not to be read.\n")
    here.kept.record("s1", {"My Project/left_out.md": hashlib.sha256(b"sent by the person").hexdigest()}, workspace=str(here.work))
    (here.folder / "notes.md").write_text("The pangolin came after the copy.\n")
    S.index_folder("s1", ME)
    said = here.ended()
    assert said["state"] == "ready" and said["files"] == 1, said
    held = here.place.path_for(said["corpus"]).read_bytes()
    assert b"axolotl" not in held and b"pangolin" not in held
    # A share that is no more, or another folder in its place: refused, and what there is can still be removed.
    here.shared.withdrawn = True
    with pytest.raises(HTTPException) as refused:
        S.index_folder("s1", ME)
    assert refused.value.status_code == 403
    here.shared.withdrawn = False
    aside = here.folder.with_name("aside")
    here.folder.rename(aside)
    here.folder.symlink_to(aside)
    with pytest.raises(HTTPException) as refused:
        S.index_folder("s1", ME)
    assert refused.value.status_code == 403
    here.folder.unlink()
    aside.rename(here.folder)
    # Nothing left that is read: no index stays of what the copy no longer holds.
    (here.folder / "photo.png").write_bytes(b"\x89PNG")
    here.copied("photo.png")
    S.index_folder("s1", ME)
    assert here.ended()["state"] == "failed" and here.place.corpora() == []
    assert "onion.py" not in here.found("zanzibar")
    here.shared.withdrawn = True
    assert S.forget_folder_index("s1", ME)["forgotten"] is False


def test_fi8_never_through_another_copys_index(here):
    S.index_folder("s1", ME)
    assert here.ended()["state"] == "ready" and "notes.md" in here.found("quokka")
    box = SimpleNamespace(session_id="s1", sandbox_manager=SimpleNamespace(get_workspace_path=lambda _sid: str(here.work)))
    walk = here.tool.make_map_handler(box)
    assert "notes.md" in walk({}) and "2 files" in here.tool.card(box)
    here.copied("src/onion.py")         # another copy, that left the notes out
    for said in (here.found("quokka"), here.found("zanzibar"), walk({}), here.tool.card(box)):
        assert "another copy" in said and "/index" in said and "notes.md" not in said and "shed" not in said, said
    S.index_folder("s1", ME)
    assert here.ended()["files"] == 1 and "src/onion.py" in here.found("zanzibar") and "notes.md" not in walk({})
    # The same names with other words in them are another copy's too.
    (here.folder / "src/onion.py").write_text("def peel():\n    return 'narwhal'\n")
    here.copied("src/onion.py")
    assert "another copy" in here.found("zanzibar")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
