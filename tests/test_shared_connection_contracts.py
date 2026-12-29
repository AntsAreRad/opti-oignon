"""A connection that several threads share gives each its own rows.

  * SC1 -- NO READ IS REFUSED NOR GIVEN ANOTHER THREAD'S ROW: four threads ask one text of one connection at one time,
    opened by each of the ways a store is opened, encrypted or not, to be written or only read.
  * SC2 -- TWO SEARCHES AT ONCE EACH KEEP THEIR OWN SILENCES, on a connection opened as the store opens its own. Succeeds
    MQ2 (deselected by name in ``pyproject.toml``), whose own connection kept its statements: one run in a hundred was
    refused a read.

Local-only.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_mycelium_query_contracts as _mq  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402

BUDGET_S = {
    "test_sc1_no_read_is_refused_nor_given_another_threads_row[plain]": 5.0,
    "test_sc1_no_read_is_refused_nor_given_another_threads_row[only_read]": 5.0,
    "test_sc1_no_read_is_refused_nor_given_another_threads_row[factory]": 5.0,
    "test_sc2_two_searches_at_once_keep_their_own_silences": 3.0,
}

_ROWS = 400


def _shaken(db, seconds=1.0):
    """What four threads were refused, and the rows they were given that they had not asked for."""
    refused, wrong, end = [], [], time.monotonic() + seconds

    def reads(start):
        while time.monotonic() < end and len(refused) + len(wrong) < 50:
            for step in range(100):
                asked = (start + step) % _ROWS
                try:
                    row = db.execute("SELECT seven FROM number WHERE id = ?", (asked,)).fetchone()
                except Exception as error:  # noqa: BLE001 - whatever the driver says is what is counted
                    refused.append(str(error))
                    continue
                if row is None or row[0] != asked * 7:
                    wrong.append((asked, row and row[0]))

    threads = [threading.Thread(target=reads, args=(one,)) for one in (0, 97, 211, 350)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    return refused[:3], wrong[:3]


@pytest.mark.parametrize("way", ["plain", "only_read", "factory"])
def test_sc1_no_read_is_refused_nor_given_another_threads_row(tmp_path, monkeypatch, way):
    from opti_oignon import db_encryption, db_utils

    monkeypatch.setattr("opti_oignon.security_mode.is_bulbe", lambda: False)
    if way == "factory":
        monkeypatch.setattr(db_encryption, "SQLCIPHER_AVAILABLE", False)
    else:
        monkeypatch.setattr(db_utils, "_ENCRYPTION_AVAILABLE", False)
        monkeypatch.setattr(db_utils, "_ENCRYPTION_BROKEN", None)
    path = tmp_path / "shared.db"
    db = db_utils.safe_connect(path, check_same_thread=False)
    db.execute("CREATE TABLE number(id INTEGER PRIMARY KEY, seven INTEGER)")
    db.executemany("INSERT INTO number VALUES (?, ?)", [(one, one * 7) for one in range(_ROWS)])
    db.commit()
    if way == "only_read":
        db.close()
        db = db_utils.safe_connect(path, check_same_thread=False, read_only=True)
    try:
        assert _shaken(db) == ([], [])
    finally:
        db.close()


def test_sc2_two_searches_at_once_keep_their_own_silences(tmp_path):
    _st._again(_mq, "test_mq2_each_search_keeps_its_own_silences", {
        "sqlite3.connect(path, check_same_thread=False)": "sqlite3.connect(path, check_same_thread=False, cached_statements=0)",
    })(tmp_path)
