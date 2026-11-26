"""Contracts that pinned the Mycelium's shipped settings, kept under the ones block 277b ships: J3 v4 (``oo-j3v4``,
2 560) as the encoder and the bridge's rewrite off (``opti_oignon/config/mycelium.yaml``).

Each is a copy of an older contract, word for word but for what the settings changed; the older one stays in the
tree, deselected (pyproject.toml says which and why).

  * VB21 -- THE ROUTE'S VECTOR PASS UNDER THE SHIPPED ENCODER (MO9 of ``test_mycelium_route_contracts``): its
    engine serves ``oo-j3v4``, its vectors of 2 560.
  * VB22 -- THE DEADLINE STOPS THE CALLS UNDER THE SHIPPED BRIDGE (SI1 of ``test_turn_stop_and_index_contracts``):
    the bridge asks no second question, so no rewritten list is left out; the vectors and the judging are, said.
  * VB23 -- WITHIN ITS DEADLINE, UNCHANGED, UNDER THE SHIPPED BRIDGE (SI2): the bridge asked its one question, the
    encoder its vector and the judge its verdicts.
  * VB24 -- ONE VECTOR PASS AT A TIME UNDER THE SHIPPED ENCODER (MO5 of ``test_mycelium_route_contracts``, review
    1): its engine serves ``oo-j3v4``, so "no vector asked" says what the lock did.
  * VB27, VB28 -- THE AGENT'S ANSWER WITHIN ITS BOUND UNDER THE SHIPPED BRIDGE (MY5 and MY11 of
    ``test_mycelium_agent_contracts``, review 1): their bounds were sized against an answer whose silences said the
    rewrite's (85 bytes); the shipped bridge rewrites nothing, so each bound is 85 bytes lower, the room the same.
"""
import errno
import fcntl
import sqlite3
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_mycelium_agent_contracts as my  # noqa: E402
import test_mycelium_route_contracts as mo  # noqa: E402
import test_project_turn_contracts as tm  # noqa: E402
import test_turn_stop_and_index_contracts as si  # noqa: E402
from test_mycelium_place_contracts import GATE, _folder  # noqa: E402
from test_mycelium_vector_contracts import Engine, Governor, Registry  # noqa: E402
from test_project_mycelium_contracts import NOTES  # noqa: E402

BUDGET_S = {
    "test_vb21_the_routes_vector_pass_under_the_shipped_encoder": 8.0,
    "test_vb22_the_deadline_stops_the_calls_under_the_shipped_bridge": 6.0,
    "test_vb23_within_its_deadline_unchanged_under_the_shipped_bridge": 6.0,
    "test_vb24_one_vector_pass_at_a_time_under_the_shipped_encoder": 6.0,
    "test_vb27_passages_as_the_recipe_widened_them_under_the_shipped_bridge": 4.0,
    "test_vb28_a_passage_too_long_is_cut_not_dropped_under_the_shipped_bridge": 4.0,
}

# The project turn suite's fixtures (as SI's), and the route suite's own world under another name.
no_engine = tm.no_engine
owned = tm.owned
world = tm.world
chat = tm.chat
route_owned = mo.owned


def test_vb21_the_routes_vector_pass_under_the_shipped_encoder(route_owned, tmp_path, monkeypatch):
    """VB21 -- MO9 under the package's own settings as block 277b ships them (``mycelium.yaml``: oo-j3v4, 2 560):
    the route's pass is followed by the vector pass, every request admitted by the governor as background work: its
    counts said, the encoder read. A governor holding: said, exit 0, the index pass standing. An encoder the engine
    does not serve: said by name, exit 1, the index pass standing. Settings refused: nothing indexed, the store as it
    was, said, exit 1, with or without the vectors. A batch that finds the store written by another pass: the vector
    pass stops as held, said, what it wrote kept, exit 0; the next pass takes up the rest."""
    from opti_oignon.mycelium import vectors

    owned = route_owned

    def install(engine, governor):
        monkeypatch.setattr(vectors, "_registry", lambda: Registry({"oo-j3v4": engine}))
        monkeypatch.setattr(vectors, "_governor", lambda: governor)

    src = _folder(tmp_path / "src", {"gate.py": GATE, "notes.md": mo.NOTES})
    engine, governor = Engine(dim=2560), Governor()
    install(engine, governor)
    code, out = owned.run("mycelium", "index", "oo", str(src))
    assert code == 0 and "embedded" in out, out
    assert engine.calls and governor.asked and {c for _m, c in governor.asked} == {"index"}
    store = owned.mod.open_to_read("oo")
    try:
        assert store.active_encoder()["key"].startswith("oo-j3v4")
    finally:
        store.close()

    (src / "held.md").write_text("# Held\n\nwords held back.\n", encoding="utf-8")
    install(Engine(dim=2560), Governor(hold_callers={"index"}))
    code, out = owned.run("mycelium", "index", "oo", str(src))
    assert code == 0 and "1 added" in out and "held" in out, out

    (src / "refused.md").write_text("# Refused\n\nsettings refused.\n", encoding="utf-8")
    real = vectors.load_settings

    def malformed(path=None):
        raise vectors.VectorError("mycelium.yaml: vectors.batch is not a positive number")

    monkeypatch.setattr(vectors, "load_settings", malformed)
    before = mo._snapshot(owned.folder)
    for vectors_too in ((), ("--no-vectors",)):
        code, out = owned.run("mycelium", "index", "oo", str(src), *vectors_too)
        assert code == 1 and "vectors.batch" in out and "added" not in out, out
    assert mo._snapshot(owned.folder) == before, "a pass ran under settings that were refused"
    monkeypatch.setattr(vectors, "load_settings", real)

    (src / "missing.md").write_text("# Missing\n\nno encoder.\n", encoding="utf-8")
    install(Engine(dim=2560, endpoint=False), Governor())
    code, out = owned.run("mycelium", "index", "oo", str(src))
    assert code == 1 and "2 added" in out and "stopped" in out, out

    other = sqlite3.connect(owned.folder / "oo.db", timeout=mo.WAIT, check_same_thread=False)

    class Writer(Engine):
        def embed_many(self, model, texts, timeout=None):
            if not self.calls:
                other.execute("BEGIN IMMEDIATE")
            return super().embed_many(model, texts, timeout)

    install(Writer(dim=2560), Governor())
    try:
        code, out = owned.run("mycelium", "index", "oo", str(src))
    finally:
        other.rollback()
        other.close()
    assert code == 0 and "held" in out and "another pass writes the store" in out, out
    install(Engine(dim=2560), Governor())
    code, out = owned.run("mycelium", "index", "oo", str(src))
    assert code == 0 and "embedded" in out, out
    store = owned.mod.open_to_read("oo")
    try:
        lacking = store.db.execute("SELECT COUNT(*) FROM part WHERE embed_sha NOT IN (SELECT embed_sha FROM vector)")
        assert lacking.fetchone()[0] == 0
    finally:
        store.close()


def test_vb22_the_deadline_stops_the_calls_under_the_shipped_bridge(chat, monkeypatch):
    project, _added = tm._indexed(chat, {"notes.md": NOTES.encode()})
    asked, kept = si._spied(chat, monkeypatch, slow=0.8)
    monkeypatch.setattr(chat.turn, "DEADLINE_S", 0.3)
    started = time.monotonic()
    ctx = chat.builder.build_context(project.id, si.QUESTION)
    answered = time.monotonic()
    si._join_turn_threads()
    assert answered - started < 0.7 and "lexical stages answered" in ctx.said, (answered - started, ctx.said)
    kinds = [kind for kind, _at in asked]
    assert kinds == ["bridge", "bridge answered"], ("a call left after the deadline", kinds)
    assert asked[1][1] > answered, "the question already sent did not run to its end"
    for stage in ("dense", "rerank"):
        assert "deadline passed" in kept.get(stage, ""), (stage, kept)
    assert "rewrite" not in kept, ("the shipped bridge asks no second question", kept)


def test_vb23_within_its_deadline_unchanged_under_the_shipped_bridge(chat, monkeypatch):
    from opti_oignon.mycelium import search

    project, _added = tm._indexed(chat, {"notes.md": NOTES.encode()})
    asked, kept = si._spied(chat, monkeypatch)
    ctx = chat.builder.build_context(project.id, si.QUESTION)
    si._join_turn_threads()
    assert ctx.source == "mycelium" and "lexical stages answered" not in ctx.said, ctx.said
    kinds = [kind for kind, _at in asked]
    assert kinds.count("bridge") == 1 and kinds.count("encoder") == 1 and kinds.count("judge") == 1, kinds
    assert kinds.count("judging") == 1, kinds
    assert not any("deadline" in why for why in kept.values()), kept
    store = chat.place.open_to_read(f"project_{project.id}")
    try:
        assert search.Searcher(store).stop is None
    finally:
        store.close()


def test_vb24_one_vector_pass_at_a_time_under_the_shipped_encoder(route_owned, tmp_path, monkeypatch):
    """VB24 -- MO5 under the shipped encoder: ``place.one_vector_pass()`` holds the stores' folder itself, no file
    made: a second holder in this process is refused by name (another vector pass is under way), and so is one while
    another process holds it; released, it is taken again. A folder that cannot be locked refuses the pass by name.
    Through the route, while another holds it: the index pass stands, no vector asked, the vectors said to be left,
    exit 0. Two vector passes at once -> RED."""
    from opti_oignon.mycelium.store import StoreError

    owned = route_owned
    src = _folder(tmp_path / "src", {"gate.py": GATE})
    code, out = owned.run("mycelium", "index", "oo", str(src), "--no-vectors")
    assert code == 0, out
    names = sorted(p.name for p in owned.folder.iterdir())
    with owned.mod.one_vector_pass():
        with pytest.raises(StoreError, match="another vector pass is under way"):
            with owned.mod.one_vector_pass():
                pass
        assert sorted(p.name for p in owned.folder.iterdir()) == names, "the lock made a file"
        engine = Engine(dim=2560)
        from opti_oignon.mycelium import vectors

        monkeypatch.setattr(vectors, "_registry", lambda: Registry({"oo-j3v4": engine}))
        monkeypatch.setattr(vectors, "_governor", lambda: Governor())
        (src / "new.md").write_text(mo.NOTES, encoding="utf-8")
        code, out = owned.run("mycelium", "index", "oo", str(src))
        assert code == 0 and "1 added" in out and "another vector pass is under way" in out, out
        assert engine.calls == []
    with owned.mod.one_vector_pass():
        pass
    child = mo._child_holding(owned.folder)
    try:
        with pytest.raises(StoreError, match="another vector pass is under way"):
            with owned.mod.one_vector_pass():
                pass
    finally:
        child.kill()
        child.wait()

    def refusing(fd, op):
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(fcntl, "flock", refusing)
    with pytest.raises(StoreError, match="cannot be held"):
        with owned.mod.one_vector_pass():
            pass


def test_vb27_passages_as_the_recipe_widened_them_under_the_shipped_bridge(owned, tmp_path, monkeypatch):
    """VB27 -- MY5 under the shipped bridge, its bound 85 bytes lower (the rewrite's silence the answer no longer
    says, review 1).
    MY5 -- a long module: the part that names the rare word comes cited path:first-last over 20 lines at least,
    around it; two parts of one file found together come as one passage; k 0 gives one passage, 50 at most ten, and
    a k that is text is said; no query is said; the answer stays within its bound, said; a file changed since is
    'modified', a file removed 'gone'. A passage cut to its part, or an unbounded answer -> RED."""
    import re

    many = {f"walk{i:02d}.py": f'"""Walker {i}."""\n\n\ndef walk{i:02d}(x):\n    """Walk the steps {i}."""\n'
                                f"    return x + {i}\n" for i in range(14)}
    root = _folder(tmp_path / "src", {"long.py": my._long_module(), "gate.py": GATE, **many})
    my._index(owned, "oo", root)
    handle = owned.tool.make_handler(my._cloned(tmp_path, "s1", root))
    found = handle({"query": "zanzibarish", "k": 1})
    [(path, first, last)] = re.findall(r"\[(long\.py):(\d+)-(\d+)\]", found)
    first, last = int(first), int(last)
    rare = my._long_module().split("\n").index('    """Step 10: zanzibarish."""') + 1
    assert last - first + 1 >= 20 and first <= rare <= last, (first, last, rare)
    both = handle({"query": "step9 step10", "k": 2})
    assert len(re.findall(r"\[long\.py:", both)) == 1, both
    assert len(re.findall(r"^\[", handle({"query": "walk the steps", "k": 0}), re.M)) == 1
    assert len(re.findall(r"^\[", handle({"query": "walk the steps", "k": 50}), re.M)) == 10
    assert "k is a whole number" in handle({"query": "step", "k": "3"})
    assert "needs a query" in handle({})
    monkeypatch.setattr(owned.tool, "MAX_BYTES", 3915)
    bounded = handle({"query": "walk the steps", "k": 10})
    assert len(bounded.encode("utf-8")) <= 3915 and "the answer's bound" in bounded, len(bounded.encode("utf-8"))
    (root / "gate.py").write_text(GATE.replace("Check one", "Changed"), encoding="utf-8")
    assert "(modified)" in handle({"query": "check_entity", "k": 1})
    (root / "gate.py").unlink()
    assert "(gone)" in handle({"query": "check_entity", "k": 1})


def test_vb28_a_passage_too_long_is_cut_not_dropped_under_the_shipped_bridge(owned, tmp_path):
    """VB28 -- MY11 under the shipped bridge, its bound 85 bytes lower (the rewrite's silence the answer no
    longer says, review 1).
    MY11 (review 1) -- a section of thirty long lines, past the answer's bound alone, and a small note: the answer
    gives the section's first lines, its citation saying which, and names the note it had no room for; a function of
    four hundred lines gives lines within the agent loop's bound, never an answer without text. Merges chain: three
    parts of one file, the third bridging the first two, give one passage. An answer emptied by one long passage, or
    past the loop's lines -> RED."""
    import re

    long_lines = "\n".join(f"Line {i} " + "word " * 100 for i in range(30))
    big = "def big(x):\n" + "".join(f"    x = x + {i}\n" for i in range(400)) + "    return x\n"
    root = _folder(tmp_path / "src", {"guide.md": "# Guide\n\n" + long_lines + "\n", "small.md": my.NOTES,
                                       "big.py": big})
    my._index(owned, "oo", root)
    handle = owned.tool.make_handler(my._cloned(tmp_path, "s1", root))
    said = handle({"query": "guide word zanzibar inventory", "k": 2})
    assert "Line 0 word" in said and "the answer's bound" in said, said[:300]
    assert "small.md" in said, said[-300:]
    said = handle({"query": "big", "k": 10})
    assert "x = x + 0" in said and said.count("\n") <= owned.tool.MAX_LINES + 10, said.count("\n")
    from opti_oignon.mycelium.search import Searcher

    store = owned.tool.corpus_for(owned.tool.workspace_root(my._cloned(tmp_path, "s2", root)))[1]
    searcher = Searcher(store)
    hit = next(h for h in searcher.search("big return x", 10, stages=("lexical",)) if h["path"] == "big.py")
    spans = owned.tool.widened(searcher, [dict(hit, first=1, last=20), dict(hit, first=41, last=60),
                                          dict(hit, first=15, last=45)])
    assert [(s["first"], s["last"]) for s in spans] == [(1, 60)], [(s["first"], s["last"]) for s in spans]
    assert re.search(r"\[guide\.md:\d+-\d+\]", handle({"query": "guide word", "k": 1}))
    # Review 2: one line longer than the bound, then a small note; bytes, not characters; lines in all; a file that
    # shrank since.
    wide = _folder(tmp_path / "wide", {"wide.py": "WIDE = '" + "zanzibar " * 3000 + "'\n", "small.md": my.NOTES,
                                       "box.md": "# Box\n\n" + "\n".join(chr(0x2500) * 300 for _ in range(60)) + "\n",
                                       "mod.py": "def mod(x):\n" + "".join(f"    x = x + {i}\n" for i in range(30))
                                       + "    return x\n"})
    my._index(owned, "wide", wide)
    wide_handle = owned.tool.make_handler(my._cloned(tmp_path, "s9", wide))
    said = wide_handle({"query": "zanzibar inventory", "k": 2})
    assert "zanzibar inventory of the gate" in said, said[:400]
    assert len(said.encode("utf-8")) <= owned.tool.MAX_BYTES
    real_bytes = owned.tool.MAX_BYTES
    owned.tool.MAX_BYTES = 3315         # room for the note's lines, not for the wide line's first
    try:
        said = wide_handle({"query": "zanzibar", "k": 2})       # the wide line first, the note second
    finally:
        owned.tool.MAX_BYTES = real_bytes
    assert "zanzibar inventory of the gate" in said and "wide.py" in said, said[:600]
    said = wide_handle({"query": "Box", "k": 1})
    assert "[box.md:" in said and chr(0x2500) in said, said[:300]
    assert len(said.encode("utf-8")) <= owned.tool.MAX_BYTES and said.count("\n") + 1 <= owned.tool.MAX_LINES
    said = handle({"query": "big return x walk", "k": 10})
    assert said.count("\n") + 1 <= owned.tool.MAX_LINES, said.count("\n")
    (wide / "mod.py").write_text("def mod(x):\n" + "".join(f"    x = x + {i}\n" for i in range(18)) + "    return x\n",
                                 encoding="utf-8")
    cited = re.findall(r"\[mod\.py:(\d+)-(\d+)\]", wide_handle({"query": "mod", "k": 1}))
    held = len((wide / "mod.py").read_text(encoding="utf-8").split("\n"))     # the lines as the index reads them
    assert cited and all(int(last) <= held for _first, last in cited), (cited, held)
