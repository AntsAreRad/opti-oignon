"""The Mycelium's first sort by the words: a document whose other parts and opening match too comes first.

  * FS1 -- A FILE THAT SPEAKS OF IT THROUGHOUT comes before one with a single close passage.
  * FS2 -- NO FILE FILLS THE LIST: its best part alone rises, its others keep their own place.
  * FS3 -- THE OPENING COUNTS: a file whose title or summary holds the words comes before one that names them once.
  * FS4 -- WHAT THE SEARCHER MAY NOT READ GIVES NOTHING: a secret source's parts raise no file and are never listed.
  * FS5 -- CODE KEEPS ITS ORDER: only documents trade places, among the places they held."""
import sqlite3

import pytest

from opti_oignon.mycelium.chunk import MAX_CHARS
from opti_oignon.mycelium.index import Indexer
from opti_oignon.mycelium.search import Searcher
from opti_oignon.mycelium.store import Store

BUDGET_S = {
    "test_fs1_a_file_that_speaks_of_it_throughout": 5.0,
    "test_fs2_no_file_fills_the_list": 5.0,
    "test_fs3_the_opening_counts": 5.0,
    "test_fs5_code_keeps_its_order": 5.0,
    "test_fs4_what_may_not_be_read_gives_nothing": 5.0,
}
FILLER = " ".join(f"word{n}" for n in range(60))


def _notes(*sections):
    """A text of one part a section: each as long as a part may be."""
    out = []
    for text in sections:
        left = MAX_CHARS - len(text) - 1        # to the very last character, so that no line of the next one fits
        out.append(f"{text}\n" + ("y" * 99 + "\n") * (left // 100 - 1) + "z" * (left % 100 + 99) + "\n")
    return "".join(out).encode()


def _code(*said):
    rest = "".join(f"    value{n} = {n}\n" for n in range(12))
    return "\n\n".join(f"def f{n}():\n    '{text}'\n{rest}" for n, text in enumerate(said)).encode()


@pytest.fixture
def made(tmp_path):
    held = []

    def make(files, sensitivity="public", store=None, name="src"):
        root = tmp_path / name
        root.mkdir()
        for path, data in files.items():
            (root / path).write_bytes(data)
        if store is None:
            store = Store(tmp_path / "store.myc", lambda p, **_k: sqlite3.connect(p, check_same_thread=False))
            held.append(store)
        Indexer(store).index(name, root, sensitivity=sensitivity)
        return store

    yield make
    for store in held:
        store.close()


def _paths(store, query, n=100, allow=("public",)):
    path_of = dict(store.db.execute("SELECT p.id, f.path FROM part p JOIN file f ON f.id = p.file"))
    return [path_of[i] for i, _s in Searcher(store, allow=allow).lexical(query, n)]


NOISE = {f"noise{n}.txt": _notes(f"{FILLER} other{n}") for n in range(12)}


def test_fs1_a_file_that_speaks_of_it_throughout(made):
    """FS1 -- the file with one close passage kept before the one that speaks of it in every section -> RED."""
    store = made({**NOISE,
                  "once.txt": _notes("nothing here", FILLER, FILLER, "zanzibar roost, a zanzibar"),
                  "all.txt": _notes("nothing here", FILLER, FILLER, f"zanzibar roost and {FILLER[:60]}",
                                   f"zanzibar roost then {FILLER[:60]}", f"zanzibar roost with {FILLER[:60]}")})
    assert _paths(store, "zanzibar roost")[0] == "all.txt"


def test_fs2_no_file_fills_the_list(made):
    """FS2 -- every part of the best file raised, the other files pushed out of the first passages -> RED."""
    store = made({**NOISE,
                  "all.txt": _notes(*[f"zanzibar roost {n} and {FILLER[:60]}" for n in range(6)]),
                  "once.txt": _notes("nothing here", FILLER, FILLER, "zanzibar roost, a zanzibar")})
    assert _paths(store, "zanzibar roost", 2) == ["all.txt", "once.txt"]


def test_fs3_the_opening_counts(made):
    """FS3 -- a file that names the words once, far in, before the one they open -> RED."""
    store = made({**NOISE,
                  "deep.txt": _notes("nothing here", FILLER, FILLER, FILLER, "zanzibar roost"),
                  "about.txt": _notes(f"zanzibar roost {FILLER[:30]}", FILLER, FILLER, FILLER)})
    assert _paths(store, "zanzibar roost")[0] == "about.txt"


def test_fs4_what_may_not_be_read_gives_nothing(made):
    """FS4 -- a secret source's part listed, or its words counted for a file that may be read -> RED."""
    store = made({**NOISE, "a.txt": _notes(FILLER, FILLER, FILLER, "zanzibar roost")})
    before = Searcher(store, allow=("public",)).lexical("zanzibar roost")
    made({f"s{n}.txt": _notes("zanzibar roost", "zanzibar roost") for n in range(3)}, "secret", store, "hidden")
    after = Searcher(store, allow=("public",)).lexical("zanzibar roost")
    assert [i for i, _s in after] == [i for i, _s in before] and len(after) == 1


def test_fs5_code_keeps_its_order(made, monkeypatch):
    """FS5 -- a file of code moved by the documents' order, or raised itself -> RED."""
    store = made({**NOISE,
                  "a.py": _code("roost", "zanzibar roost", "zanzibar roost", "zanzibar roost"),
                  "b.py": _code("one", "two", "three", "four", "zanzibar roost, a zanzibar"),
                  "deep.txt": _notes("nothing here", FILLER, FILLER, FILLER, "zanzibar roost"),
                  "about.txt": _notes(f"zanzibar roost {FILLER[:30]}", FILLER, FILLER, FILLER)})
    now = _paths(store, "zanzibar roost")
    monkeypatch.setattr(Searcher, "REST", 0.0)
    monkeypatch.setattr(Searcher, "OPENING", 0.0)
    before = _paths(store, "zanzibar roost")
    held = [n for n, path in enumerate(before) if path.endswith(".py")]
    assert len(held) >= 2 and [now[n] for n in held] == [before[n] for n in held]
    assert before != now and before.index("deep.txt") == now.index("about.txt")
