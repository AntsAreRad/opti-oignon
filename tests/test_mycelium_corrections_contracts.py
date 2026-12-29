#!/usr/bin/env python3
"""Contracts of the corrections the Mycelium's audit of December 2026 asked for.

  * MA1 -- A PROJECT'S INSTRUCTIONS ARE ITS USER'S: they stand in the head of its turns, in the user's words before a
    tool turn, and never inside the envelope that quotes its files as data; the passages keep their places.
  * MA2 -- A STORE BEING WRITTEN: a locked database is said locked, not wrongly keyed; whoever reads during a pass
    reads the store as it was; past the pass's memory, the turn and the agent are told to ask again.
  * MA3 -- THE VECTORS STAY: the second question of a chat reads no vector again, a pass that moved them does.
  * MA4 -- WORDS ALONE ARE SAID: a search whose vectors gave nothing says so, unless the settings want none; the two
    tables of the forms agree (in place of PQ4).
  * MA5 -- A PARAGRAPH ON ONE LINE: found by its last sentence as by its first, given to the agent with what was
    found, cited by its line; a unit of code past MAX_CODE is cut too (in place of MR8).
  * MA6 -- THE CUTTER'S VERSION: 8 (in place of MR10).
  * MA7 -- NO LINE LEFT OUT: comments that stand alone are in a part, a short one with what it stands above.
  * MA8 -- ONE FILE NEVER SINKS THE PASS: half a character in a string, line ends of three kinds, a cutter that fails.
  * MA9 -- A BIG DATA FILE costs in proportion to its size.
  * MA10 -- A DAMAGED STORE is made again by the pass that is asked for; one that is not of a folder never holds
    another folder's index back. On a doubt nothing is removed: a store that cannot be opened is put aside, one that is
    not encrypted yet is left, one whose sources cannot be told is refused; a secret source stays secret.
  * MA11 -- WHAT IS LEFT OUT IS NAMED, with why: a folder's index, the owner's command.
  * MA12 -- VECTORS THAT WAIT are taken up again while the application lives, and said after it started again;
    how far a pass is, is said meanwhile.
  * MA13 -- ACCESS TOKENS keep a file out; an example's does not.
  * MA14 -- A LONG QUESTION is searched by its two ends.
  * MA15 -- WHO SEES THE INDEXES: a session that is not the owner's sees the projects' alone (GR4's rules hold).
  * MA16 -- GO, JAVA, KOTLIN AND C# have their symbols.
  * MA17 -- LONG INSTRUCTIONS NEVER COST THE ANSWER: past the room of the window's head their end is cut, and said.

Local-only (the public distribution ships no tests).
"""
import dataclasses
import hashlib
import importlib
import io
import re
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_chat_loader_contracts as _ld  # noqa: E402
import test_folder_index_contracts as fi  # noqa: E402
import test_mycelium_growth_contracts as gr  # noqa: E402
import test_mycelium_link_contracts as rs  # noqa: E402
import test_project_facts_contracts as pq  # noqa: E402
import test_project_mycelium_contracts as pm  # noqa: E402
import test_project_turn_contracts as tm  # noqa: E402

from opti_oignon.mycelium import chunk  # noqa: E402
from opti_oignon.mycelium.chunk import cut  # noqa: E402
from opti_oignon.mycelium.index import Indexer  # noqa: E402
from opti_oignon.mycelium.search import Searcher  # noqa: E402

no_engine = tm.no_engine
owned = tm.owned
world = tm.world
chat = tm.chat
here = fi.here

BUDGET_S = {
    "test_ma1_the_instructions_are_the_users": 6.0,
    "test_ma1b_a_tool_turn_hears_them_too": 2.0,
    "test_ma2_a_locked_database_is_said_locked": 3.0,
    "test_ma2b_a_store_read_during_a_pass": 8.0,
    "test_ma3_the_vectors_stay_from_a_question_to_the_next": 6.0,
    "test_ma4_words_alone_are_said": 8.0,
    "test_ma5_a_paragraph_on_one_line": 6.0,
    "test_ma5b_the_cut_by_size": 2.0,
    "test_ma6_the_cutters_version": 16.0,
    "test_ma7_no_line_left_out": 2.0,
    "test_ma8_one_file_never_sinks_the_pass": 4.0,
    "test_ma9_a_big_data_file": 6.0,
    "test_ma10_a_damaged_store_is_made_again": 10.0,
    "test_ma10b_never_on_a_doubt": 3.0,
    "test_ma10c_what_a_damaged_store_still_says_is_kept": 4.0,
    "test_ma11_what_is_left_out_is_named": 10.0,
    "test_ma12_vectors_that_wait_are_taken_up": 10.0,
    "test_ma13_access_tokens": 3.0,
    "test_ma14_a_long_question": 2.0,
    "test_ma15_who_sees_the_indexes": 6.0,
    "test_ma16_more_languages": 2.0,
    "test_ma17_long_instructions_never_cost_the_answer": 3.0,
}
ASKED = "Answer in Occitan, always."
LONG = " ".join(f"Clause {n} of the lease says nothing of note." for n in range(230)) + " The caution is nine hundred florins."


def _folder(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return root


def _store(tmp_path, files, name="s"):
    store = rs._plain(tmp_path / f"{name}.db")
    root = _folder(tmp_path / name, files)
    indexer = Indexer(store)
    return store, root, indexer, indexer.index("docs", root)


# --- MA1 ----------------------------------------------------------------------------------------------------------


def test_ma1_the_instructions_are_the_users(chat, monkeypatch):
    executor = importlib.import_module("opti_oignon.executor")
    from opti_oignon.context_optimizer import ContextOptimizer

    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    chat.store.update_project(project.id, system_instructions=ASKED)
    lookup = SimpleNamespace(get_project_for_conversation=lambda _c: project.id, get_project=chat.store.get_project)
    monkeypatch.setattr(executor, "PROJECT_CONTEXT_AVAILABLE", True)
    monkeypatch.setattr(executor, "_project_store", lookup)
    monkeypatch.setattr(executor, "_trigger_detector", None)
    monkeypatch.setattr(executor, "_project_context_builder", chat.builder)
    monkeypatch.setattr(type(chat.builder), "available", True)
    engine = object.__new__(executor.Executor)
    results = {}
    said = []
    part = engine._project_part("zanzibar_quartz plan", "c1", said.append, results, always=True)
    assert part is not None, said
    text, _label = part
    assert "zanzibar_quartz" in text and ASKED not in text, text
    assert ASKED in executor._project_instructions(project.id) and "untrusted" not in executor._project_instructions(project.id)
    whole = chat.builder.build_context(project.id, "zanzibar_quartz plan")
    files = whole.of_files()
    assert ASKED in whole.context_text and ASKED not in files.context_text, files.context_text
    assert [files.context_text[at:at + 12] for at in files.passage_starts] == [
        whole.context_text[at:at + 12] for at in whole.passage_starts] and files.passage_starts, files.passage_starts
    holder = SimpleNamespace(_project_builder=chat.builder, _estimate_tokens=lambda text, model: len(text) // 4)
    zoned, _zone = ContextOptimizer._inject_project_context(holder, project_id=project.id, query="zanzibar_quartz plan",
                                                            budget_tokens=4096, model="m")
    assert "zanzibar_quartz" in zoned and ASKED not in zoned, zoned
    bare = chat.builder.build_system_instructions_only(project.id).of_files()
    assert bare.context_text == "", bare
    # The head of a turn, as its executor lays it: the line that adds them stands before any engine is asked.
    written = (_ld.REPO / "opti_oignon" / "executor.py").read_text(encoding="utf-8")
    head = written.split("system_prompt = system_prompt + system_prompt_suffix", 1)[1].split("_volatile_parts: list", 1)[0]
    assert "system_prompt = system_prompt + _project_instructions(_active_project_id)" in head
    for broken in (SimpleNamespace(), SimpleNamespace(get_project=lambda _p: None),
                   SimpleNamespace(get_project=lambda _p: (_ for _ in ()).throw(OSError("away")))):
        monkeypatch.setattr(executor, "_project_store", broken)
        assert executor._project_instructions(project.id) == ""


def test_ma1b_a_tool_turn_hears_them_too(monkeypatch):
    from opti_oignon import agentic_executor as agentic

    label = (["file"], ["file:abc"])
    for part, wanted in ((("\n\n<untrusted>Odile</untrusted>", label), f"{ASKED}\n\n<untrusted>Odile</untrusted>"),
                         (None, ASKED), (RuntimeError("away"), ASKED)):

        def compose(*_args, _part=part, **_kwargs):
            if isinstance(_part, Exception):
                raise _part
            return _part

        engine = agentic.AgenticExecutor(executor=SimpleNamespace(_project_part=compose,
                                                                  project_instructions=lambda _c: f"\n\n{ASKED}"),
                                         tool_executor=SimpleNamespace())
        assert engine._project_messages("who?", "c1", None, "m", agentic._Turn()) == [{"role": "user", "content": wanted}]


# --- MA2, MA3, MA4 ------------------------------------------------------------------------------------------------


def test_ma2_a_locked_database_is_said_locked(tmp_path, monkeypatch):
    from opti_oignon import db_encryption as de

    if not de.SQLCIPHER_AVAILABLE:
        pytest.skip("no SQLCipher here")
    monkeypatch.setattr(de, "_get_db_encryption_key", lambda: b"k" * 32)
    path = tmp_path / "held.db"
    writer = de.get_encrypted_connection(path, enforce_encryption=False)
    writer.execute("CREATE TABLE one(x)")
    writer.commit()
    writer.execute("BEGIN EXCLUSIVE")
    with pytest.raises(sqlite3.OperationalError, match="is locked"):
        de.get_encrypted_connection(path, enforce_encryption=False, timeout=0.05)
    writer.rollback()
    writer.close()
    monkeypatch.setattr(de, "_get_db_encryption_key", lambda: b"z" * 32)
    with pytest.raises(RuntimeError, match="key verification failed"):
        de.get_encrypted_connection(path, enforce_encryption=False)


def test_ma2b_a_store_read_during_a_pass(chat, monkeypatch):
    from opti_oignon.mycelium import store as store_mod

    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    corpus = f"project_{project.id}"

    def asked_while_writing():
        writer = chat.place.open_to_write(corpus, make=False)
        try:
            writer.begin()
            file_id = writer.db.execute("SELECT id FROM file").fetchone()[0]
            writer.db.executemany("INSERT INTO part(file, kind, symbol, first, last, sha256) VALUES (?, 'x', ?, 1, 1, '')",
                                  [(file_id, "s" * 900) for _ in range(8000)])
            return chat.builder.build_context(project.id, "zanzibar_quartz plan")
        finally:
            writer.db.rollback()
            writer.close()

    ctx = asked_while_writing()
    assert ctx.source == "mycelium" and "zanzibar_quartz" in ctx.context_text, ("the store as it was", ctx.said)
    monkeypatch.setattr(store_mod, "SPILL_BYTES", 4096)
    ctx = asked_while_writing()
    assert "being updated" in ctx.said and ctx.chunks_used == 0 and "cannot be read" not in ctx.said, ctx.said
    tool = chat.turn.tool
    assert tool._not_found("/x", {"mine": "the store's schema cannot be read: database is locked"}) == tool.BEING_WRITTEN


def test_ma3_the_vectors_stay_from_a_question_to_the_next(chat, monkeypatch):
    from opti_oignon.mycelium import search

    project, added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    chat.indexer.index_mycelium(project.id)
    reads, real = [], search.from_blobs
    monkeypatch.setattr(search, "from_blobs", lambda blobs, dim: reads.append(len(blobs)) or real(blobs, dim))
    for _ in range(3):
        ctx = chat.builder.build_context(project.id, "zanzibar_quartz plan")
        assert ctx.source == "mycelium" and "by meaning" not in ctx.said, ctx.said
    assert reads == [1], ("the matrix is read once", reads)
    path = Path(added["notes.md"].file_path)
    path.write_text(pm.NOTES + "\n# More\n\nAnother zanzibar_quartz line, long enough.\n", encoding="utf-8")
    assert chat.indexer.index_mycelium(project.id) == []
    chat.builder.build_context(project.id, "zanzibar_quartz plan")
    assert len(reads) == 2, ("a pass moved the vectors", reads)
    tool = chat.turn.tool
    asked = []
    for n in range(tool.MAX_MATRICES + 2):
        other, _ = tm._indexed(chat, {"notes.md": pm.NOTES.encode()}, name=f"p{n}")
        asked.append(other.id)
        chat.builder.build_context(other.id, "zanzibar_quartz plan")
    assert len(tool._matrices) == tool.MAX_MATRICES, list(tool._matrices)
    corpus = f"project_{other.id}"
    held = str(chat.place.path_for(corpus))
    before = tool._matrices[held]
    assert before[2]
    chat.place.remove_store(corpus)
    assert held not in tool._matrices, "the vectors of a store removed stay"
    chat.place.open_to_write(corpus).close()
    after = chat.place.open_to_read(corpus)
    # A disk may give the new file the number of the old: the store itself says it is another.
    with monkeypatch.context() as patched:
        patched.setattr(tool, "_file_now", lambda path, mode: before[0])
        tool._matrices.clear()
        tool._matrices[held] = before
        assert tool.matrices_of(after) == {}, "a store made where another was passes for it"
        assert tool.matrices_of(after) is tool._matrices[held][2]
    after.close()
    tool._matrices.clear()
    chat.builder.build_context(project.id, "zanzibar_quartz plan")
    [gone] = tool._matrices
    Path(gone).unlink()
    chat.builder.build_context(asked[0], "zanzibar_quartz plan")
    assert len(tool._matrices) == 1
    assert all(Path(path).exists() for path in tool._matrices), "the vectors of a store that is gone stay in memory"


def test_ma4_words_alone_are_said(chat, monkeypatch):
    from opti_oignon import project_facts as facts
    from opti_oignon.mycelium import vectors

    project, _added = pm._project(chat, {"notes.md": pm.NOTES.encode(), "scan.pdf": b"%PDF-1.4\x00\x01\x02" * 64})
    assert chat.indexer.index_mycelium(project.id, vectors=False) == []
    ctx = chat.builder.build_context(project.id, "zanzibar_quartz plan")
    assert ctx.chunks_used and "search by meaning gave nothing" in ctx.said and "scan.pdf" in ctx.said, ctx.said
    assert facts.said_form(ctx.said) == {"form": "words_left", "files": 1}
    real = vectors.load_settings
    with monkeypatch.context() as patched:
        patched.setattr(vectors, "load_settings", lambda *a: dataclasses.replace(real(*a), enabled=False))
        assert "by meaning" not in chat.builder.build_context(project.id, "zanzibar_quartz plan").said

    written = (_ld.REPO / "frontend/src/lib/chat/loaderWords.ts").read_text(encoding="utf-8")
    block = written.split("const PROJECT_SAID", 1)[1].split("\n];", 1)[0]
    theirs = re.findall(r"\[\s*/\^(.+?)\$/,\s*'project_(\w+)'", block, re.S)
    ours = [(p.pattern.removeprefix("\\A").removesuffix("\\Z"), form) for p, form, _names in facts.SAID]
    assert all(p.pattern.startswith("\\A") and p.pattern.endswith("\\Z") and p.flags == int(re.ASCII)
               for p, _f, _n in facts.SAID)
    assert [(p.replace("\\/", "/"), form) for p, form in theirs] == ours and len(ours) == 9, (theirs, ours)
    words = "the search by meaning gave nothing: names and full text answered"
    samples = {
        "unreadable": "the project's Mycelium store cannot be read (DatabaseError): no project passage",
        "search_failed": "the project's Mycelium search failed (TimeoutError)",
        "rag_serves": "the project holds files its Mycelium store does not: the knowledge base serves it",
        "lexical": "the search took longer than 10 s: the lexical stages answered",
        "left": pq._LEFT, "lexical_left": "the search took longer than 2.5 s: the lexical stages answered; " + pq._LEFT,
        "updating": chat.turn._unanswered("p", sqlite3.OperationalError("database is locked")).said,
        "words": words, "words_left": f"{words}; {pq._LEFT}"}
    assert [facts.said_form(one)["form"] for one in samples.values()] == list(samples)
    forms = re.findall(r"^\t(\w+): \[", written.split("const PROJECT_FORMS", 1)[1].split("};", 1)[0], re.M)
    assert forms == list(samples), forms
    out = _ld._node("words", {"sample": _ld._SAMPLE, "ranAs": [], "replays": {},
                              "statuses": [f"[!] Project context: {one}" for one in samples.values()]})
    assert all(out["statuses"]) and len(set(out["statuses"])) == len(samples), out["statuses"]


# --- MA5 to MA9 ---------------------------------------------------------------------------------------------------


def test_ma5_a_paragraph_on_one_line(owned, tmp_path):
    root = _folder(tmp_path / "home", {"lease.md": f"# The lease\n\n{LONG}\n\nThe end.\n"})
    tm.my._index(owned, "home", root)
    store = owned.place.open_to_read("home")
    try:
        parts = store.db.execute("SELECT kind, first, last, sha256, embed_sha FROM part WHERE first = 3 AND last = 3").fetchall()
        assert len(parts) == 4 and len({row[3] for row in parts}) == 1 and len({row[4] for row in parts}) == 4, parts
        searcher = Searcher(store)
        hit = searcher.search("caution florins", stages=("lexical",))[0]
        assert (hit["first"], hit["last"], searcher.verify(hit)) == (3, 3, "fresh"), hit
        given = searcher.read(hit)
        assert given.endswith("nine hundred florins.") and len(given) <= chunk.MAX_CHARS and given[0] == "C", given[:80]
        texts = dict(Indexer(store)._part_texts("none yet"))
        assert sum("florins" in text for text in texts.values()) == 1 and {row[4] for row in parts} <= set(texts)
    finally:
        store.close()
    said = owned.tool.make_handler(tm.my._cloned(tmp_path, "s1", root))({"query": "caution florins", "k": 1})
    assert "The caution is nine hundred florins." in said and "characters of this line left out" in said, said[:400]
    assert len(said.encode()) <= owned.tool.MAX_BYTES
    many = tm.my._cloned(tmp_path, "s2", _folder(tmp_path / "long", {"one.txt": "".join(
        f"Sentence {n} speaks of zanzibar quartz and of the number {n * 7} in the story. " for n in range(700))}))
    tm.my._index(owned, "long", tmp_path / "long")
    said = owned.tool.make_handler(many)({"query": "zanzibar quartz story number", "k": 5})
    assert "speaks of zanzibar quartz" in said and "left out by the answer's bound" not in said, said[:300]
    assert 6000 < len(said.encode()) <= owned.tool.MAX_BYTES, len(said.encode())
    short = "word " * 300
    assert owned.tool._shown(short) == short and "more characters" in owned.tool._shown("x=1;" * 300)
    # In a file of code, a string of many words is not a paragraph: its line is cut as it always was.
    assert "more characters" in owned.tool._shown(short, code=True) and owned.tool._shown(short, [(0, 1500)], True) == short
    assert owned.tool._shown(LONG).startswith("Clause 0") and "more characters" in owned.tool._shown(LONG)


def test_ma5b_the_cut_by_size():
    lines = ["# Guide", ""] + [f"Paragraph {n} " + "word " * 180 for n in range(20)] + ["x" * (3 * chunk.MAX_CHARS), LONG, "end"]
    for path in ("guide.md", "guide.txt"):
        parts = cut(path, lines)
        assert all(sum(len(line) + 1 for line in lines[p.first - 1:p.last]) <= chunk.MAX_CHARS or p.first == p.last for p in parts)
        assert {n for p in parts for n in range(p.first, p.last + 1)} >= {n for n, line in enumerate(lines, 1) if line.strip()}
        assert [chunk.run_of(p.kind) for p in parts if p.first == 23] == [None], "a row of data stays whole"
        runs = [chunk.run_of(p.kind) for p in parts if p.first == p.last == 24]
        assert runs[0][0] == 0 and runs[-1][1] == len(LONG) and all(a[1] == b[0] for a, b in zip(runs, runs[1:])), runs
        assert "".join(chunk.body_of(p.kind, lines, 24, 24) for p in parts if p.first == p.last == 24) == LONG
        assert all(LONG[end - 2:end] == ". " for _start, end in runs[:-1]), "a run ends at a sentence"
    small = ["def f():"] + [f"    x{n} = '{'y' * 100}'" for n in range(40)]
    assert [(p.first, p.last) for p in cut("a.py", small)] == [(1, 41)]
    large = ["def f():"] + [f"    x{n} = '{'y' * 250}'" for n in range(40)]
    parts = cut("a.py", large)
    assert len(parts) == 2 and parts[0].defines and (parts[0].first, parts[-1].last) == (1, 41), parts
    assert chunk.run_of("text~2@x-3") is None and chunk.run_of("text") is None


def test_ma6_the_cutters_version(tmp_path, monkeypatch):
    from opti_oignon.mycelium import index as index_mod

    assert index_mod.CHUNKER_VERSION == chunk.CHUNKER_VERSION == 8
    monkeypatch.setattr(index_mod, "CHUNKER_VERSION", 6)
    rs.test_rs14_the_cutter(tmp_path, monkeypatch)


def test_ma7_no_line_left_out():
    body = [f"    x{n} = {n}" for n in range(8)]
    lines = ["import os", "", "", "def a():", *body, "", "# The quokka rule.", "", "", "def b():", *body, "",
             *[f"# A long note, line {n}." for n in range(7)], "", "", "class C:", "    y = 1", "",
             "    # Above the cache.", "", "    # The cache.", "    kept = {}", "", "    def m(self):", *["    " + one for one in body],
             "", "# The very end."]
    parts = cut("m.py", lines)
    seen = {n for p in parts for n in range(p.first, p.last + 1)}
    assert seen >= {n for n, line in enumerate(lines, 1) if line.strip()}, "a line stands in no part"
    [b] = [p for p in parts if p.symbol == "b"]
    assert lines[b.first - 1] == "# The quokka rule.", (b.first, b.last)
    assert [(p.kind, p.last - p.first + 1) for p in parts if p.kind == "comment"] == [("comment", 7), ("comment", 1)], parts


def test_ma8_one_file_never_sinks_the_pass(tmp_path, monkeypatch, caplog):
    from opti_oignon.mycelium import index as index_mod
    from opti_oignon.mycelium.index import file_lines

    half = 'def f():\n    """Half \\ud800 of a character."""\n    raise ValueError("the wallaby \\ud800 fell")\n'
    files = {"half.py": half, "head.py": '"""A \\ud800 head."""\n', "old.py": "x = 1\rdef old():\r    return 'numbat'\r",
             "mixed.py": "def one():\r\n    return 1\n\rdef two():\n    return 'bilby'\r\n", "good.md": "# Good\n\nThe quoll.\n"}
    store, root, _indexer, counts = _store(tmp_path, files)
    try:
        assert counts["added"] == 5, counts
        searcher = Searcher(store)
        for word, name in (("wallaby", "half.py"), ("numbat", "old.py"), ("bilby", "mixed.py"), ("quoll", "good.md")):
            hit = searcher.search(word, stages=("lexical",))[0]
            assert hit["path"] == name and searcher.verify(hit) == "fresh", (word, hit)
        assert {"old", "one", "two"} <= {row[0] for row in store.db.execute("SELECT name FROM symbol")}
        assert file_lines(root, "old.py") == ["x = 1", "def old():", "    return 'numbat'", ""]
        assert chunk.lines_of("a\r\nb\rc\nd") == ["a\r", "b", "c", "d"]
    finally:
        store.close()
    real = index_mod.cut

    def failing(rel, lines, plain=False):
        if rel == "good.md" and not plain:
            raise IndexError("list index out of range")
        return real(rel, lines, plain)

    monkeypatch.setattr(index_mod, "cut", failing)
    store, _root, _indexer, counts = _store(tmp_path, files, "again")
    try:
        assert counts["added"] == 5 and "good.md" in caplog.text and "quoll" not in caplog.text, caplog.text
        assert Searcher(store).search("quoll", stages=("lexical",))[0]["path"] == "good.md"
    finally:
        store.close()


def test_ma9_a_big_data_file():
    many = 30_000
    shapes = {"d.yaml": ["top:"] + [f"  key_{n}: {n}" for n in range(many)],
              "d.py": ["D = {"] + [f'    "key_{n}": {n},' for n in range(many)] + ["}"],
              "d.ts": ["export const D = {"] + [f"    k{n}: f{n}({n})," for n in range(many)] + ["}"],
              "d.md": [f"- `key_{n}` is {n}" for n in range(many)]}
    for path, lines in shapes.items():
        began = time.process_time()
        parts = cut(path, lines)
        took = time.process_time() - began
        assert len(parts) >= many // chunk.WINDOW and took < 1.5, (path, len(parts), took)
    assert len(cut("d.yaml", shapes["d.yaml"])[0].defines) == many + 1
    began = time.process_time()
    cut("M.java", ["public " * 60_000 + "class A {", "}"])
    assert time.process_time() - began < 1.0, "a line of modifiers costs the square of its length"


# --- MA10 to MA12 -------------------------------------------------------------------------------------------------


def _spoil(path):
    """The pages of a store written over past its first one: its head still says what it was."""
    data = bytearray(path.read_bytes())
    data[4096:] = b"\x5a" * (len(data) - 4096)
    path.write_bytes(bytes(data))


def test_ma10_a_damaged_store_is_made_again(here, chat, monkeypatch):
    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    spoiled = chat.place.folder() / f"project_{project.id}.db"
    _spoil(spoiled)
    assert chat.builder.build_context(project.id, "zanzibar_quartz plan").chunks_used == 0
    S = fi.S
    S.index_folder("s1", fi.ME)
    said = here.ended()
    assert said["state"] == "ready" and said["files"] == 2, ("a project's damaged store holds no folder back", said)
    assert "wombat" not in here.found("zanzibar") and "src/onion.py" in here.found("zanzibar")
    assert chat.indexer.index_mycelium(project.id) == []
    assert "zanzibar_quartz" in chat.builder.build_context(project.id, "zanzibar_quartz plan").context_text
    mine = here.place.path_for(here.folders.corpus_of(here.folder))
    here.tool._evict_gone()
    for held in list(here.tool._open.values()):
        held[-1].close()
    here.tool._open.clear()
    _spoil(mine)
    assert "/index" in here.found("zanzibar") and "makes it again" in here.found("zanzibar"), here.found("zanzibar")
    assert "made anew" in S.read_folder_index("s1", fi.ME)["said"]
    S.index_folder("s1", fi.ME)
    said = here.ended()
    assert said["state"] == "ready" and "damaged" in said["said"] and "src/onion.py" in here.found("zanzibar"), said


def test_ma10b_never_on_a_doubt(chat, monkeypatch):
    from opti_oignon.mycelium import store as store_mod

    place = chat.place
    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    corpus = f"project_{project.id}"
    path = place.path_for(corpus)
    aside = path.with_name(path.name + place.UNREAD)
    whole, connect = path.read_bytes(), store_mod._safe_connect

    def raised(driver):
        def refused(_path, read_only=False):
            try:
                raise driver
            except Exception as exc:
                raise RuntimeError(f"SQLCipher key verification failed for {_path}. The key is wrong.") from exc
        return refused

    monkeypatch.setattr(place, "can_open_sealed", lambda: True)
    not_one = sqlite3.DatabaseError("file is not a database")
    sealed = b"\x07" * len(whole)
    # Whatever the file, an error of the disk or a writer says nothing of it; the last: not encrypted yet, a key loads.
    for error, held in ((sqlite3.OperationalError("disk I/O error"), sealed),
                        (sqlite3.OperationalError("database is locked"), sealed), (not_one, whole)):
        path.write_bytes(held)
        monkeypatch.setattr(store_mod, "_safe_connect", raised(error))
        with pytest.raises(RuntimeError):
            place.open_sound(corpus)
        assert path.read_bytes() == held and not aside.exists(), error
    path.write_bytes(sealed)
    monkeypatch.setattr(store_mod, "_safe_connect", connect)
    monkeypatch.setattr(place, "can_open_sealed", lambda: False)
    with pytest.raises(Exception, match="not a database"):
        place.open_sound(corpus)
    assert path.read_bytes() == sealed and not aside.exists(), "a store no key here can judge was touched"
    monkeypatch.setattr(place, "can_open_sealed", lambda: True)
    store, remade = place.open_sound(corpus)
    store.close()
    assert remade.aside and remade.sources is None and aside.read_bytes() == sealed, "put aside, never removed"
    assert corpus in place.corpora() and len(place.corpora()) == 1
    path.write_bytes(sealed)
    with pytest.raises(Exception, match="not a database"):
        place.open_sound(corpus)
    assert path.read_bytes() == sealed, "one at most is put aside: the other is left"
    place.remove_every_store()
    assert list(place.folder().iterdir()) == [], "the wipe takes what was put aside too"


def test_ma10c_what_a_damaged_store_still_says_is_kept(chat, tmp_path, capsys, monkeypatch):
    from opti_oignon.mycelium import route
    from opti_oignon.mycelium import store as store_mod

    place = chat.place
    for name, sensitivity in (("hidden", "secret"), ("open", None)):
        _folder(tmp_path / name, {f"{n}.md": f"# {name} {n}\n\n" + "Many words of it. " * 60 for n in range(30)})
        assert route.index("malformed", str(tmp_path / name), name, sensitivity, vectors=False) == 0
    path = place.path_for("malformed")
    sound = path.read_bytes()
    check = store_mod.Store.check

    def ended(self):
        try:
            check(self)
        except store_mod.StoreDamaged:
            self.db.close()     # as the encrypted driver: nothing more on a connection that met a damaged page
            raise

    monkeypatch.setattr(store_mod.Store, "check", ended)
    assert route.index("malformed", str(tmp_path / "open"), "open", vectors=False) == 0
    assert "made again" not in capsys.readouterr().out, "a name is no damage"
    data = bytearray(sound)
    data[-8 * 4096:] = b"\x5a" * (8 * 4096)
    path.write_bytes(bytes(data))
    assert route.index("malformed", str(tmp_path / "open"), "open", vectors=False) == 0
    out = capsys.readouterr().out
    assert "was damaged: made again" in out and f"hidden ({tmp_path / 'hidden'})" in out, out
    assert route.index("malformed", str(tmp_path / "hidden"), "hidden", vectors=False) == 0
    store = place.open_to_read("malformed")
    assert dict(store.db.execute("SELECT name, sensitivity FROM source")) == {"hidden": "secret", "open": "private"}
    store.close()
    _spoil(path)
    torn = path.read_bytes()
    capsys.readouterr()
    assert route.index("malformed", str(tmp_path / "hidden"), "hidden", vectors=False) != 0
    said = capsys.readouterr()
    assert "--sensitivity" in said.out + said.err and path.read_bytes() == torn, said
    assert route.index("malformed", str(tmp_path / "hidden"), "hidden", "secret", vectors=False) == 0


def test_ma11_what_is_left_out_is_named(here, tmp_path, capsys):
    from opti_oignon.mycelium import route

    folder = _folder(here.folder, {"logo.png": b"\x89PNG", ".env": "A=1", "data/rows.md": "# Rows\n", "blob.md": b"\x00\x01",
                                   "late.md": "# Late\n", "notes.md": "# Notes\n\nThe quokka.\n"})
    here.copied("notes.md", "logo.png", ".env", "data/rows.md", "blob.md", "late.md")
    (folder / "late.md").write_text("# Late, changed\n")
    fi.S.index_folder("s1", fi.ME)
    said = here.ended()
    assert said["state"] == "ready" and said["files"] == 1 and "5 of its 6 file(s) left out" in said["said"], said
    for words in ("logo.png (a kind the Mycelium does not read)", ".env (a secret's name)", "blob.md (not text)",
                  "data/rows.md (in a folder of data or of built files)", "late.md (changed or gone since it was copied"):
        assert words in said["said"], (words, said["said"])
    assert route.index("mine", str(folder), vectors=False) == 0
    out = capsys.readouterr().out
    assert "logo.png: a kind the Mycelium does not read" in out and "1 folder not entered: data" in out, out
    plain = _folder(tmp_path / "many", {f"p{n:02}.png": b"\x89" for n in range(14)} | {"a.md": "# A\n"})
    assert route.index("many", str(plain), vectors=False) == 0
    out = capsys.readouterr().out
    assert "and 4 more" in out and out.count(".png:") == route.MAX_NAMED, out


def test_ma12_vectors_that_wait_are_taken_up(here, monkeypatch):
    from opti_oignon.mycelium import vectors

    folders, timers = here.folders, []

    class Timer:
        def __init__(self, delay, run):
            self.delay, self.run = delay, run

        def start(self):
            timers.append(self)

    busy = [True]

    class Embedder:
        def __init__(self, encoder, timeout_s=None):
            self.encoder = encoder

        def texts(self, texts):
            if busy[0]:
                raise vectors.Held("the engine is busy")
            return [[0.25, 0.5, 0.75] for _ in texts], set()

    monkeypatch.setattr(vectors, "Embedder", Embedder)
    monkeypatch.setattr(folders, "threading", SimpleNamespace(Timer=Timer, Thread=folders.threading.Thread, Lock=folders.threading.Lock))
    fi.S.index_folder("s1", fi.ME)
    said = here.ended()
    until = time.monotonic() + 5
    while not timers and time.monotonic() < until:
        time.sleep(0.01)
    assert "waits" in said["said"] and [t.delay for t in timers] == [folders.RESUME_S], (said, timers)
    folders._now.clear()        # the application started again: what waits is read from the store
    again = fi.S.read_folder_index("s1", fi.ME)
    assert "waits" in again["said"] and "0 of 2 texts" in again["said"] and "ask for the index again" in again["said"], again
    folders._now[folders.corpus_of(here.folder)] = {"state": "ready", "said": said["said"]}
    timers.pop().run()
    assert len(timers) == 1 and "waits" in fi.S.read_folder_index("s1", fi.ME)["said"], "still busy: taken up later"
    busy[0] = False
    timers.pop().run()
    assert timers == [] and fi.S.read_folder_index("s1", fi.ME)["said"] == "", fi.S.read_folder_index("s1", fi.ME)
    folders._now.clear()
    assert fi.S.read_folder_index("s1", fi.ME)["said"] == ""
    assert not folders._taken_up(f"{folders.WAITS} (the encoder is not installed)")
    with monkeypatch.context() as patched:
        real_settings = vectors.load_settings
        patched.setattr(vectors, "load_settings", lambda *a: dataclasses.replace(real_settings(*a), enabled=False))
        patched.setattr(folders, "_vectors", lambda *a: pytest.fail("vectors made though the settings want none"))
        assert folders._resumed(folders.corpus_of(here.folder)) == []
    seen = []
    folders._now[folders.corpus_of(here.folder)] = {"state": "ready", "said": f"1 left out; {folders.WAITS} (x)"}
    with monkeypatch.context() as patched:
        patched.setattr(folders, "_resumed", lambda corpus: seen.append(folders._now[corpus]["state"]) or [])
        assert folders.resume_later(folders.corpus_of(here.folder))
        timers.pop().run()
    assert seen == ["working"] and folders._now[folders.corpus_of(here.folder)] == {"state": "ready", "said": "1 left out"}
    told, real, corpus = [], folders._told, folders.corpus_of(here.folder)
    monkeypatch.setattr(folders, "_told", lambda *said: told.append((*said[1:], real(*said), folders._now[corpus]["said"])))
    assert folders.forget(here.folder)
    fi.S.index_folder("s1", fi.ME)
    here.ended()
    assert [one[:2] for one in told] == [(2, 2)] and "now their meaning (2 of 2 texts)" in told[0][3], told


# --- MA13 to MA16 -------------------------------------------------------------------------------------------------


def _docx(text):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as made:
        made.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
                                             'package/2006/content-types"/>')
        made.writestr("word/document.xml", '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
                      f'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')
    return out.getvalue()


def test_ma13_access_tokens(tmp_path, monkeypatch):
    from opti_oignon.mycelium.index import holds_private_key

    seed = hashlib.sha256(b"made up for this contract").hexdigest()
    host = "gh" + "p_" + (seed + "Zz")[:40]
    cloud = "AK" + "IA" + "Q7ZK2MWT5XR3BN6V"
    store, _root, indexer, counts = _store(tmp_path, {"a.txt": f"token: {host}\n", "b.txt": f"id {cloud}\n", "c.txt": "The quoll.\n"})
    try:
        assert counts["keys"] == 2 and counts["added"] == 1, counts
        assert sorted(indexer.left_out) == [(name, "a key or a token written in it") for name in ("a.txt", "b.txt")]
    finally:
        store.close()
    # A document read before the rule: its kept text is judged again when its parts are cut again.
    from opti_oignon.mycelium import index as index_mod

    memo = _docx("The token is " + host)
    with monkeypatch.context() as before:
        before.setattr(index_mod, "ACCESS_TOKEN", re.compile(rb"(?!x)x"))
        before.setattr(index_mod, "CHUNKER_VERSION", 7)
        store, root, indexer, counts = _store(tmp_path, {"memo.docx": memo}, "old")
        assert counts["added"] == 1, counts
    try:
        counts = indexer.index("docs", root)
        assert counts["keys"] == 1 and indexer.left_out == [("memo.docx", "a key or a token written in it")], counts
        kept = store.db.execute("SELECT COUNT(*) FROM extract WHERE body LIKE ?", (f"%{host}%",)).fetchone()[0]
        assert kept == 0 and Searcher(store).search("token", stages=("lexical",)) == [] and store.meta("rewrite")
    finally:
        store.close()
    for example in ("AK" + "IAIOSFODNN7EXAMPLE", "gh" + "p_" + "x" * 40, "gh" + "p_short", "x" + cloud, "words alone"):
        assert not holds_private_key(example.encode()), example


def test_ma14_a_long_question(chat, monkeypatch):
    from opti_oignon.mycelium import tool

    long = "Where is the wombat? " + "filler " * 20_000 + "And who fed the quokka?"
    asked = tool.asked_of(long)
    assert len(asked) <= tool.MAX_QUERY and asked.startswith("Where is the wombat?") and asked.endswith("fed the quokka?")
    assert tool.asked_of("short") == "short"
    seen = []
    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    monkeypatch.setattr(chat.turn, "_search", lambda corpus, query, *a, **k: seen.append(query) or ([], {}))
    chat.turn.passages(project.id, [pf.file_path for pf in chat.store.list_files(project.id)], long)
    assert seen == [asked]


def test_ma15_who_sees_the_indexes(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from opti_oignon.api import routes_mycelium as routes
    from opti_oignon.mycelium import place

    def owner(user):
        if user.get("id") != 1:
            raise HTTPException(status_code=403)
        return user

    monkeypatch.setattr(routes, "_require_owner", owner)
    gr.test_gr4_the_routes_read_and_never_write(tmp_path, monkeypatch)
    assert {"papers", "vault"} < set(place.corpora())
    assert [one["corpus"] for one in routes.list_corpora({"id": 2})] == ["project_0123abcd-012"]
    for corpus in ("papers", "vault", "none"):
        with pytest.raises(HTTPException) as refused:
            routes.draw_corpus(corpus, "", {"id": 2})
        assert refused.value.status_code == 404 and refused.value.detail == "Nothing is indexed under that name."
        with pytest.raises(HTTPException):
            routes.files_near(corpus, 1, {"id": 2})
    assert routes.draw_corpus("project_0123abcd-012", "", {"id": 2})["files"] == 1


def test_ma16_more_languages():
    pad = ["        a();", "        b();", "        c();", "        d();"]
    java = ["package shop;", "", "public class Orders {", "    private int kept = 0;", "", "    @Override",
            "    public List<String> find(String name) {", "        if (name == null) {", "            return helper(name);", "        }",
            *pad, "    }", "", "    static void count() {", *pad, "    }", "}"]
    names = {d[0] for p in cut("Orders.java", java) for d in p.defines}
    assert names == {"Orders", "find", "count"}, names
    [find] = [p for p in cut("Orders.java", java) if any(d[0] == "find" for d in p.defines)]
    assert java[find.first - 1].strip() == "@Override", find
    kotlin = ["class Shop(val n: Int) {", "    fun open(day: String): Int {", *pad, "    }", "}", "", "fun main() {", *pad, "}"]
    assert {d[0] for p in cut("Shop.kt", kotlin) for d in p.defines} == {"Shop", "open", "main"}
    sharp = ["namespace A;", "public sealed class Cart", "{", "    public async Task<int> Total(int n)", "    {", *pad, "    }", "}"]
    assert {d[0] for p in cut("Cart.cs", sharp) for d in p.defines} == {"Cart", "Total"}
    go = ["package main", "", "type Order struct {", *pad, "}", "", "func (o *Order) Find(n string) error {", *pad, "}", "", "func main() {", *pad, "}"]
    assert {d[0] for p in cut("a.go", go) for d in p.defines} == {"Order", "Find", "main"}
    assert {n for p in cut("Orders.java", java) for n in range(p.first, p.last + 1)} >= {n for n, one in enumerate(java, 1) if one.strip()}


def test_ma17_long_instructions_never_cost_the_answer(monkeypatch):
    executor = importlib.import_module("opti_oignon.executor")
    asked = " ".join(f"Rule {n}: cite the clause." for n in range(400))
    head = f"You are kind.\n\n{executor._PROJECT_INSTRUCTIONS}\n{asked}"
    laid, caps = [], {8192: 700, 32768: 1500}

    def plan(_conversation, *, count, system, model_window, **_rest):
        used, cap = sum(count(one) for one in system), caps[model_window]
        laid.append(system)
        over = SimpleNamespace(motive="system", figures=(used, cap)) if used > cap else None
        return SimpleNamespace(refusal=over, rung=model_window, system=system)

    def compose(planned, num_ctx):
        over = plan("c", count=lambda text: len(text) // 4, system=planned.system, model_window=num_ctx or planned.rung)
        return SimpleNamespace(refusal=over.refusal, num_ctx=num_ctx or planned.rung, num_predict=100, accounted=50,
                               tokens=50, limit=5000, system=planned.system)

    engine = object.__new__(executor.Executor)
    monkeypatch.setattr(type(engine), "_estimate_tokens", lambda self, text, _model: len(text) // 4)
    admitted = [None]
    for name, value in (("_onion_plan_window", plan), ("_onion_compose_window", compose), ("NETWORK_MANAGER_AVAILABLE", False),
                        ("conversation_manager", SimpleNamespace(get_mirror_messages=lambda _c: [])),
                        ("_withdrawn_sources", lambda: ()), ("_turn_index_for", lambda _c: None),
                        ("_onion_forgo", lambda _d: None), ("_governor_admit", lambda *a, **k: admitted[0])):
        monkeypatch.setattr(executor, name, value)

    def turn(system, window):
        return engine._onion_window(conversation_id="c", routing=SimpleNamespace(model="m"), system_prompt=system,
                                    capability_block="The tools.", user_content="?", turn_origin="typed", turn_segments=(),
                                    turn_label=((), ()), images=0, tail=(), bound=(window, None, True, None),
                                    stop=SimpleNamespace(is_set=lambda: False))

    for window, decision in ((32768, None), (8192, None), (32768, SimpleNamespace(admitted=True, num_ctx=8192))):
        admitted[0] = decision
        done = turn(head, window)
        assert done.leaves is None and done.shortened, (window, done.motive, done.figures)
        given = done.window.system[0]
        cap = caps[8192 if decision else window]
        assert given.startswith("You are kind.") and "Rule 0:" in given and given.endswith(executor._INSTRUCTIONS_CUT)
        assert cap * 0.9 < sum(len(one) // 4 for one in done.window.system) <= cap, (cap, len(given) // 4)
        assert done.window.system[1:] == laid[0][1:], "the rest of the head is untouched"
    admitted[0] = None
    done = turn(head[:900], 32768)
    assert done.leaves is None and not done.shortened and done.window.system[0] == head[:900]
    done = turn("You are kind. " * 900, 32768)
    assert (done.leaves, done.motive) == ("refused", "system"), "a head too long by itself is refused, as before"
    written = (_ld.REPO / "opti_oignon" / "executor.py").read_text(encoding="utf-8")
    assert "if _onion.shortened:\n                status(" in written, "the person is told"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
