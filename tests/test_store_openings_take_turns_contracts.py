"""Contracts for opening and closing encrypted stores: in turn, so the server cannot stop itself.

The SQLite inside the SQLCipher driver (3.51.1) takes two of its own mutexes in opposite orders when one thread
opens a store while another closes its last connection: each waits for the other, the opening holds the
interpreter's lock, and the whole process stops. SQLite 3.51.2 repairs it; the driver does not ship it yet.

  * TT1 -- MANY READERS NEVER STOP THE PROCESS: on the real driver, three threads that open, read and close one WAL
    store finish; the bare driver under the same load is what stops.
  * TT2 -- EVERY CONNECTION TAKES ITS TURN: the driver's ``connect`` is called in one place of the package, under the
    lock; closing waits for the lock, and so does a connection dropped without a close.

Local-only, and skipped where the SQLCipher binding is not installed.
"""
from __future__ import annotations

import ast
import gc
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("sqlcipher3")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _allium_census import modules as package_modules  # noqa: E402
from _isolation import isolate, source  # noqa: E402

BUDGET_S = {
    "test_tt1_many_readers_never_stop_the_process": 20.0,
    "test_tt2_every_connection_takes_its_turn": 5.0,
}

_DBE = "opti_oignon.db_encryption"
_SOURCE = Path(__file__).resolve().parents[1] / "opti_oignon" / "db_encryption.py"

_LOAD = '''
import importlib.util, sys, threading, time
spec = importlib.util.spec_from_file_location("turns_probe", sys.argv[1])
dbe = importlib.util.module_from_spec(spec); sys.modules["turns_probe"] = dbe; spec.loader.exec_module(dbe)
KEY = "\\"x'" + "11" * 32 + "'\\""
def opened():
    conn = dbe._cipher_connect(sys.argv[2], timeout=10)
    conn.execute("PRAGMA key = " + KEY); conn.execute("PRAGMA journal_mode=WAL")
    return conn
conn = opened(); conn.execute("CREATE TABLE t(a)"); conn.commit(); conn.close()
end = time.monotonic() + float(sys.argv[3])
def reader():
    while time.monotonic() < end:
        conn = opened(); conn.execute("SELECT count(*) FROM t").fetchone(); conn.close()
threads = [threading.Thread(target=reader) for _ in range(3)]
[one.start() for one in threads]; [one.join() for one in threads]
print("finished")
'''


def test_tt1_many_readers_never_stop_the_process(tmp_path):
    asked = [sys.executable, "-c", _LOAD, str(_SOURCE), str(tmp_path / "store.db"), "6"]
    try:
        done = subprocess.run(asked, capture_output=True, text=True, timeout=18, cwd=tmp_path)
    except subprocess.TimeoutExpired:
        pytest.fail("three readers of one store stopped the process for good")
    assert done.stdout.strip() == "finished", done.stderr[-800:]


def test_tt2_every_connection_takes_its_turn(tmp_path):
    callers = []
    for path in package_modules().values():
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                callers += [function.name for node in ast.walk(function) if isinstance(node, ast.Call)
                            and ast.unparse(node.func).endswith("_sqlcipher_module.connect")]
    assert callers == ["_cipher_connect"], callers

    row = sqlite3.Row
    loaded, restore = isolate(targets={_DBE: source("db_encryption.py")})
    try:
        _closed_in_turn(loaded[_DBE], str(tmp_path / "store.db"))
    finally:
        restore()
        sqlite3.Row = row


def _closed_in_turn(dbe, store):
    class Seen:
        def __init__(self):
            self.lock, self.turns = threading.RLock(), 0

        def __enter__(self):
            self.lock.acquire()
            self.turns += 1

        def __exit__(self, *_):
            self.lock.release()

    dbe._OPEN_CLOSE_LOCK = seen = Seen()
    conn = dbe._cipher_connect(store)
    assert seen.turns == 1
    conn.close()
    assert seen.turns == 2
    del conn
    dropped = dbe._cipher_connect(store)
    before = seen.turns
    del dropped
    gc.collect()
    assert seen.turns > before, "a dropped connection closed out of turn"
