"""Contracts of the Mycelium's repairs: what a French question, a mixed project, a waiting vector pass and an ordinary
document met in it.

  * MR1 -- BOTH LANGUAGES: a question the bridge puts into English is asked of the names and the words in English and
    as typed, so a French document is found by its own words; the vectors get it as typed, an English question is
    asked once. (Supersedes MB2 of tests/test_mycelium_bridge_contracts.py.)
  * MR2 -- PAST THE DEADLINE: the search of the lexical stages is asked the English the bridge had given, and the words
    typed.
  * MR3 -- A MIXED PROJECT: one passage of the knowledge base after every two of the store's, so a PDF's passage is in
    a turn whose budget the store's passages would fill.
  * MR4 -- A WAITING VECTOR PASS IS SAID, AND TAKEN UP AGAIN: by itself, one retry at a time for a project, a bounded
    number of times. (Supersedes PM6 of tests/test_project_mycelium_contracts.py.)
  * MR5 -- A STORE BEING WRITTEN: past the connection's wait, the turn says to ask again, not that the store cannot be
    read; the knowledge base never takes its place, whether the source is secret being unknown then.
  * MR6 -- ACCENTS IN THE TURN INDEX: a word is whole with its accents, and met without them; on plain ASCII, the rule
    measured. (Supersedes TI4 of tests/test_turn_index_contracts.py.)
  * MR7 -- A FENCE HOLDS NO HEADING; a fence never closed hides none.
  * MR8 -- PROSE IS CUT BY ITS SIZE TOO: no part of prose over MAX_CHARS but one line alone; code is cut as before.
    (With MR9, supersedes VB28 of tests/test_mycelium_shipped_turn_contracts.py.)
  * MR9 -- THE BOUND OF THE AGENT'S ANSWER holds as VB28 held it, under the cut it was written with.
  * MR10 -- THE CUTTER'S VERSION moved with what it cuts; RS14 of tests/test_mycelium_link_contracts.py, superseded,
    holds for the rest.
  * MR11 -- ORDINARY FILES: a byte order mark costs a Python file no symbol; a cp1252 document is read; bytes that are
    no text are not; .tsx has its declarations.
  * MR12 -- SECRETS: a private key written in a file keeps it out whatever its name, and out once one is added; the
    marker alone does not; `prod.env` and a service account's file are secrets by name.
  * MR13 -- WHAT IS LEFT OUT IS SAID by the command, by kind and by content.
  * MR14 -- A PASS KEEPS NO FILE'S TEXT once it is written, whatever the source's size; a renamed file is still one."""
import base64
import sqlite3
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mycelium_bridge_contracts as mb  # noqa: E402
import test_mycelium_link_contracts as rs  # noqa: E402
import test_mycelium_route_contracts as mo  # noqa: E402
import test_mycelium_shipped_turn_contracts as vb  # noqa: E402
import test_project_both_sources_contracts as bs  # noqa: E402
import test_project_mycelium_contracts as pm  # noqa: E402
import test_project_turn_contracts as tm  # noqa: E402
import test_turn_index_contracts as tic  # noqa: E402

from opti_oignon.mycelium.chunk import cut  # noqa: E402
from opti_oignon.mycelium.index import Indexer  # noqa: E402
from opti_oignon.mycelium.search import Searcher  # noqa: E402
from opti_oignon.mycelium.store import Store  # noqa: E402

BUDGET_S = {
    "test_mr1_a_french_question_in_both_languages": 5.0,
    "test_mr2_past_the_deadline_the_english_already_given": 6.0,
    "test_mr3_a_mixed_project": 6.0,
    "test_mr4_a_waiting_vector_pass": 10.0,
    "test_mr5_a_store_being_written": 6.0,
    "test_mr6_accents_in_the_turn_index": 2.0,
    "test_mr7_a_fence_holds_no_heading": 2.0,
    "test_mr8_prose_is_cut_by_its_size_too": 2.0,
    "test_mr9_the_bound_of_the_agents_answer": 6.0,
    "test_mr10_the_cutters_version": 20.0,
    "test_mr11_ordinary_files": 4.0,
    "test_mr12_secrets": 4.0,
    "test_mr13_what_is_left_out_is_said": 6.0,
    "test_mr14_a_pass_keeps_no_files_text": 5.0,
}

no_engine = tm.no_engine
owned = tm.owned
world = tm.world
chat = tm.chat
seams = mb.seams
corpus = mb.corpus
ti = tic.ti
route_owned = mo.owned

CLEF = ("# Sauvegardes\n\nLes sauvegardes chiffr\u00e9es sont gard\u00e9es trente jours, puis effac\u00e9es.\n\n"
        "# Autre\n\nRien ici.\n")


def _store(tmp_path, files, name="s"):
    root = tmp_path / name
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    store = Store(tmp_path / f"{name}.myc", sqlite3.connect)
    return store, root, Indexer(store).index("src", root)


def _held(store):
    return {row[0] for row in store.db.execute("SELECT path FROM file")}


def test_mr1_a_french_question_in_both_languages(corpus, seams, tmp_path):
    """MR1 -- the words typed left out of the full text (a French document never found by them), an English question
    asked twice, or the vectors asked the English -> RED."""
    model = mb.Model()
    seams(mb.Registry({"m-4b": model}), mb.Governor())
    asked = {}
    searcher = Searcher(corpus["store"], bridge=mb.bridge())
    for stage in ("lexical", "symbols"):
        real = getattr(searcher, stage)
        setattr(searcher, stage, lambda q, *a, _r=real, _s=stage: asked.setdefault(_s, []).append(q) or _r(q, *a))
    searcher.dense = lambda q, n=100: asked.setdefault("dense", []).append(q) or []
    searcher.search(mb.FRENCH_QUESTION)
    assert asked["symbols"] == [f"{mb.FRENCH_QUESTION}\n{mb.ENGLISH}"]
    assert asked["lexical"] == [f"{mb.ENGLISH}\n{mb.FRENCH_QUESTION}", mb.REWRITE]
    assert asked["dense"] == [mb.FRENCH_QUESTION]
    asked.clear()
    model.calls.clear()
    searcher.search("how does the gate probe a summary")
    assert asked["lexical"][0] == "how does the gate probe a summary" == asked["symbols"][0]
    assert not [c for c in model.calls if c["messages"][-1]["content"].startswith("You are a professional French")]
    store, _root, _counts = _store(tmp_path, {"notes.md": CLEF})
    try:
        class English:
            settings = None

            def english(self, question, silent=None):
                return "how long are encrypted backups kept"

            def rewritten(self, question, silent=None):
                return ""

        hits = Searcher(store, bridge=English()).search("combien de temps les sauvegardes chiffrees sont gardees ?",
                                                        stages=("symbols", "lexical"))
        assert hits and hits[0]["path"] == "notes.md", hits
    finally:
        store.close()


def test_mr2_past_the_deadline_the_english_already_given(chat, monkeypatch):
    """MR2 -- the bridge's answer lost with the search past its deadline, or the words typed lost -> RED."""
    from opti_oignon.mycelium import search

    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    real, asked = search.Searcher.lexical, []

    def lexical(self, query, n=100):
        asked.append(query)
        return real(self, query, n)

    def slow(self, query, n=100):
        time.sleep(1.0)
        return []

    monkeypatch.setattr(search.Searcher, "lexical", lexical)
    monkeypatch.setattr(search.Searcher, "dense", slow)
    monkeypatch.setattr(search.Searcher, "_scores", lambda self, query: time.sleep(1.0))
    monkeypatch.setattr(chat.turn, "DEADLINE_S", 0.5)
    question = "o\u00f9 est gard\u00e9 le plan ?"
    turn = chat.turn.passages(project.id, [f.file_path for f in chat.store.list_files(project.id)], question)
    assert "lexical stages answered" in turn.said and turn.passages, (turn.said, turn.state)
    assert asked[-1] == f"where is the zanzibar plan kept\n{question}", asked


def test_mr3_a_mixed_project(chat, monkeypatch):
    """MR3 -- the knowledge base's passages all after the store's (cut first by the budget) -> RED."""
    project, _added = bs._both(chat)
    from opti_oignon.mycelium.turn import Turn

    held = [{"name": "notes.md", "first": n, "last": n, "text": f"passage {n} " + "word " * 300, "state": "fresh"}
            for n in range(1, 9)]
    pdf = next(f.file_path for f in chat.store.list_files(project.id) if f.file_path.endswith("scan.pdf"))
    monkeypatch.setattr(chat.turn, "passages", lambda *a, **k: Turn("both", passages=held, uncovered=(pdf,)))
    ctx = chat.builder.build_context(project.id, "zanzibar_quartz plan", budget_tokens=1600)
    assert "from the scan" in ctx.context_text and ctx.source == "mycelium+rag", ctx.context_text[-300:]
    at = [ctx.context_text.find(words) for words in ("passage 1 ", "passage 2 ", "from the scan", "passage 3 ")]
    assert at == sorted(at) and -1 not in at, at
    order = chat.pc._one_in_three
    assert order([1, 2, 3, 4, 5], ["a", "b", "c"]) == [1, 2, "a", 3, 4, "b", 5, "c"]
    assert order([], ["a"]) == ["a"] and order([1, 2, 3], []) == [1, 2, 3]


def test_mr4_a_waiting_vector_pass(world, monkeypatch):
    """MR4 -- a pass left to another without a word, never taken up again, taken up twice at once or for ever; and
    PM6's other rules broken -> RED."""
    from opti_oignon.mycelium import projects as stores

    with pytest.MonkeyPatch.context() as patched:
        said = stores._left
        patched.setattr(stores, "_left", lambda pid, what: [] if stores.WAITING in what else said(pid, what))
        pm.test_pm6_the_vector_pass(world)
    project, _added = pm._project(world, {"budget.py": pm.BUDGET.encode()}, name="waits")
    monkeypatch.setattr(stores, "RESUME_S", 0.05)

    def vectors():
        store = world.place.open_to_read(f"project_{project.id}")
        try:
            return store.db.execute("SELECT COUNT(*) FROM vector").fetchone()[0]
        finally:
            store.close()

    with world.place.one_vector_pass():
        left = world.indexer.index_mycelium(project.id)
        assert len(left) == 1 and stores.waits(left) and "words works" in left[0], left
        assert vectors() == 0 and stores.resume_later(project.id) is False, "two retries at once"
        time.sleep(0.2)
    until = time.monotonic() + 5
    while not vectors() and time.monotonic() < until:
        time.sleep(0.05)
    assert vectors() > 0, "the waiting pass was never taken up again"
    ran = []
    monkeypatch.setattr(stores, "RESUME_S", 0.01)
    monkeypatch.setattr(stores, "vectors", lambda pid, holding=None: ran.append(pid) or [stores.WAITING])
    until = time.monotonic() + 5
    while project.id in stores._resuming and time.monotonic() < until:
        time.sleep(0.01)
    ran.clear()
    assert stores.resume_later(project.id, tries=3) is True
    until = time.monotonic() + 5
    while len(ran) < 3 and time.monotonic() < until:
        time.sleep(0.01)
    time.sleep(0.1)
    assert ran == [project.id] * 3, ran
    assert not stores.waits(["its vector pass stopped, the encoder is missing"]) and not stores.waits([])


def test_mr5_a_store_being_written(chat, monkeypatch, caplog):
    """MR5 -- a store being written said broken, or the knowledge base answering for it (a project marked secret would
    be served through it) -> RED."""
    project, _added = tm._indexed(chat, {"notes.md": pm.NOTES.encode()})
    writer = chat.place.open_to_write(f"project_{project.id}", make=False)
    try:
        source = next(s for s in writer.sources() if s["name"] == "files")
        writer.source("files", source["root"], source["kind"], "secret")
        writer.db.execute("PRAGMA journal_mode = DELETE")
        writer.db.execute("BEGIN EXCLUSIVE")
        ctx = chat.builder.build_context(project.id, "zanzibar_quartz plan")
        assert ctx.chunks_used == 0 and chat.asked == [] and "ask again" in ctx.said, (ctx.said, chat.asked)
        assert "cannot be read" not in ctx.said and "cannot be read" not in caplog.text, ctx.said
        writer.db.rollback()
    finally:
        writer.close()
    for error, words in ((sqlite3.OperationalError("database is locked"), "ask again"),
                         (sqlite3.DatabaseError("file is not a database"), "cannot be read")):

        def refused(*args, _error=error, **kwargs):
            raise _error

        with monkeypatch.context() as patched:
            patched.setattr(chat.turn, "_search", refused)
            ctx = chat.builder.build_context(project.id, "zanzibar_quartz plan")
        assert words in ctx.said and ctx.chunks_used == 0 and chat.asked == [], (ctx.said, chat.asked)


def test_mr6_accents_in_the_turn_index(ti):
    """MR6 -- an accented word cut at its accent, not met without it, or the measured rule moved on ASCII -> RED."""
    m = ti.mod
    docs = ["Alice moved the BUILD to Lisbon", "Bob: the build-server is in Berlin", "nothing here", "lisbon lisbon",
            "the the the build", "snake_case r2-d2"]
    for question in ("Where is the build in Lisbon?", "lisbon", "Berlin BUILD-server", "", "case R2"):
        assert m.bm25_rank(question, docs) == tic._bm25(question, docs), question
    assert m.words_of("O\u00f9 va l'\u00c9quipe? R2-D2 a_b") == ["ou", "va", "l", "equipe", "r2", "d2", "a", "b"]
    french = ["la cle du garage", "une cl\u00e9 chiffr\u00e9e", "rien"]
    assert m.bm25_rank("cle chiffree", french)[0] == 1 == m.bm25_rank("cl\u00e9 CHIFFR\u00c9E", french)[0]
    assert m.bm25_rank("zzz", ["a", "b"]) == [0, 1], "ties by place"
    assert m.dense_rank([1.0, 0.0], [[0.0, 1.0], [1.0, 0.1], [0.0, 0.0]]) == [1, 0, 2]


def test_mr7_a_fence_holds_no_heading():
    """MR7 -- a comment of a shell block read as a section, or a heading hidden by a fence never closed -> RED."""
    filler = [f"words {n}" for n in range(6)]
    text = ["# Install", *filler, "```bash", "# download the thing", *filler, "```", "## Next", *filler]
    assert [p.symbol for p in cut("README.md", text)] == ["Install", "Install > Next"]
    tilde = ["# A", *filler, "~~~", "```", "# no", *filler, "~~~", "# B", *filler]
    assert [p.symbol for p in cut("a.md", tilde)] == ["A", "B"]
    never = ["# A", *filler, "```", *filler, "# B", *filler]
    assert [p.symbol for p in cut("a.md", never)] == ["A", "B"]


def test_mr8_prose_is_cut_by_its_size_too():
    """MR8 -- a part of prose longer than an encoder reads, a line lost between two parts, or code cut by size ->
    RED."""
    from opti_oignon.mycelium.chunk import MAX_CHARS

    lines = ["# Guide", ""] + [f"Paragraph {n} " + "word " * 180 for n in range(20)] + ["x" * (3 * MAX_CHARS), "end"]
    for path in ("guide.md", "guide.txt"):
        parts = cut(path, lines)
        assert len(parts) > 4 and all(sum(len(line) + 1 for line in lines[p.first - 1:p.last]) <= MAX_CHARS
                                      or p.first == p.last for p in parts), [(p.first, p.last) for p in parts]
        seen = {n for p in parts for n in range(p.first, p.last + 1)}
        assert seen >= {n for n, line in enumerate(lines, 1) if line.strip()}
    code = ["def f():"] + [f"    x{n} = '{'y' * 200}'" for n in range(40)]
    assert [(p.first, p.last) for p in cut("a.py", code)] == [(1, 41)]


def test_mr9_the_bound_of_the_agents_answer(owned, tmp_path, monkeypatch):
    """MR9 -- VB28's rules under the cut it was written with; and under the shipped one, the same section's first
    lines given whole, cited -> RED otherwise."""
    from opti_oignon.mycelium import chunk

    with monkeypatch.context() as patched:
        patched.setattr(chunk, "MAX_CHARS", 10 ** 9)
        (tmp_path / "old").mkdir()
        vb.test_vb28_a_passage_too_long_is_cut_not_dropped_under_the_shipped_bridge(owned, tmp_path / "old")
    section = "# Guide\n\n" + "\n".join(f"Line {i} " + "word " * 100 for i in range(30)) + "\n"
    root = vb._folder(tmp_path / "new", {"guide.md": section})
    vb.my._index(owned, "new", root)
    said = owned.tool.make_handler(vb.my._cloned(tmp_path, "s1", root))({"query": "guide word", "k": 1})
    assert "[guide.md:" in said and len(said.encode("utf-8")) <= owned.tool.MAX_BYTES, said[:300]


def test_mr10_the_cutters_version(tmp_path, monkeypatch):
    """MR10 -- the cut changed and its version not (a store keeps its old parts), or RS14's rules broken -> RED."""
    from opti_oignon.mycelium import chunk
    from opti_oignon.mycelium import index as index_mod

    assert index_mod.CHUNKER_VERSION == chunk.CHUNKER_VERSION == 7
    monkeypatch.setattr(index_mod, "CHUNKER_VERSION", 6)
    rs.test_rs14_the_cutter(tmp_path, monkeypatch)


def test_mr11_ordinary_files(tmp_path):
    """MR11 -- the symbols of a file lost to its byte order mark, an older Western document skipped, bytes that are no
    text indexed, a .tsx without its declarations -> RED."""
    from opti_oignon.mycelium.index import file_lines, text_of

    component = "export function Panel() {\n" + "  const a = 1;\n" * 8 + "  return <div/>;\n}\n"
    store, root, counts = _store(tmp_path, {
        "bom.py": b"\xef\xbb\xbfdef first_step():\n    return 1\n", "Panel.tsx": component,
        "vieux.txt": "Les donn\u00e9es de l'\u00e9t\u00e9 \u2013 r\u00e9sum\u00e9".encode("cp1252"),
        "blob.txt": b"\xff\xfe\x01\x02\x03rubbish\x07"})
    try:
        assert _held(store) == {"bom.py", "Panel.tsx", "vieux.txt"} and counts["skipped"] == 1, counts
        names = {row[0] for row in store.db.execute("SELECT name FROM symbol")}
        assert {"first_step", "Panel"} <= names, names
        found = Searcher(store).search("donnees resume", stages=("lexical",))
        assert found and found[0]["path"] == "vieux.txt" and Searcher(store).verify(found[0]) == "fresh", found
        assert file_lines(root, "bom.py")[0] == "def first_step():"
        assert text_of("d\u00e9j\u00e0".encode()) == "d\u00e9j\u00e0" and text_of(b"a\0b") is None
    finally:
        store.close()


def test_mr12_secrets(tmp_path):
    """MR12 -- a private key indexed under an ordinary name, kept once it is added to a held file, or a file that
    only names the marker left out -> RED."""
    from opti_oignon.mycelium.index import kept

    body = base64.b64encode(bytes(range(96))).decode()
    dashes = "-" * 5
    key = f"{dashes}BEGIN PRIVATE KEY{dashes}\n{body}\n"
    marker = f'MARK = "{dashes}BEGIN RSA PRIVATE KEY{dashes}"\n'
    escaped = '{"private_key": "' + key.replace("\n", "\\n") + '"}'
    store, root, counts = _store(tmp_path, {"config.py": f'KEY = """{key}"""\n', "scan.py": marker,
                                            "account.json": escaped, "plain.py": "a = 1\n"})
    try:
        assert _held(store) == {"scan.py", "plain.py"} and counts["skipped"] == 2, (_held(store), counts)
        (root / "plain.py").write_text(f'a = """{key}"""\n', encoding="utf-8")
        Indexer(store).index("src", root)
        assert _held(store) == {"scan.py"}
    finally:
        store.close()
    for name in ("prod.env", "service-account.json", "service_account_prod.json", "client_secret_1.json", ".env"):
        assert not kept(name), name
    for name in ("environment.py", "accounts.json", "env.md"):
        assert kept(name), name


def test_mr13_what_is_left_out_is_said(route_owned, tmp_path):
    """MR13 -- an image or an unreadable file left out of an index without a word -> RED."""
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nwords\n", encoding="utf-8")
    code, out = route_owned.run("mycelium", "index", "oo", str(root))
    assert "left out" not in out and "not indexed" not in out, out
    (root / "photo.png").write_bytes(b"PNG")
    (root / "blob.txt").write_bytes(b"\x00\x01")
    code, out = route_owned.run("mycelium", "index", "oo", str(root))
    assert "1 file left out by name" in out and "an image" in out and "1 file not indexed" in out, out


def test_mr14_a_pass_keeps_no_files_text(tmp_path, monkeypatch):
    """MR14 -- the texts of a whole source in memory at once, or a rename read as a new file -> RED."""
    import gc
    import weakref

    from opti_oignon.mycelium import index as index_mod

    class Lines(list):
        pass

    alive, most, real = weakref.WeakSet(), [], index_mod.text_lines
    Lines.__hash__ = object.__hash__

    def text_lines(data):
        lines = real(data)
        if lines is None:
            return None
        gc.collect()
        alive.add(kept := Lines(lines))
        most.append(len(alive))
        return kept

    monkeypatch.setattr(index_mod, "text_lines", text_lines)
    files = {f"f{n}.py": f"def f{n}():\n    return {n}\n" for n in range(20)}
    # What the suites before this one left in memory is not looked through again for each file.
    gc.collect()
    gc.freeze()
    try:
        store, root, counts = _store(tmp_path, files)
    finally:
        gc.unfreeze()
    try:
        assert counts["added"] == 20 and max(most) <= 2, (counts, most)
        ident = store.db.execute("SELECT id FROM file WHERE path = 'f3.py'").fetchone()
        (root / "f3.py").rename(root / "a_moved.py")
        (root / "copy.py").write_text(files["f4.py"], encoding="utf-8")
        (root / "f5.py").write_text("def changed():\n    return 5\n", encoding="utf-8")
        again = Indexer(store).index("src", root)
        assert (again["renamed"], again["added"], again["changed"], again["removed"]) == (1, 1, 1, 0), again
        assert store.db.execute("SELECT id FROM file WHERE path = 'a_moved.py'").fetchone() == ident
        assert _held(store) == (set(files) - {"f3.py"}) | {"a_moved.py", "copy.py"}
    finally:
        store.close()
