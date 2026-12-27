"""Contracts of the documents in the Mycelium: a PDF and a Word file read into lines, kept in the store, cited to the
page.

  * PG1 -- THE SCHEMA: a store of schema 4 is read as it is and moved to 5 when written, the ``extract`` table added,
    nothing cut again; from 1, 2 or 3 as well, each move whole; a whole store opened takes no lock; one of a newer
    schema is refused, untouched. (Supersedes RS1-RS5 of tests/test_mycelium_link_contracts.py.)
  * PG2 -- THE SEWING: running heads and page numbers left out, cut words whole (their hyphen kept when it is the
    word's own), ligatures as letters.
  * PG3 -- A PDF, by either reader: its pages marked, a page said for a citation; one with no word is ''; one damaged
    is ``Unread``.
  * PG4 -- A WORD FILE: headings as sections whatever the language of the style's id, a table's row on a line, long
    paragraphs on several.
  * PG5 -- THE INDEX: a document found, its citation fresh, then modified, then gone; read once, not at a second pass
    nor at a search; its text gone from the store with it.
  * PG6 -- THE READER IS HELD: past its time, its output or its memory it ends, said; ``pdftotext`` sees no
    network, no environment and no file of the user's, or does not run; nothing of the file on a command line.
  * PG7 -- READING HOLDS NO LOCK, and a pass cut short keeps what it had read.
  * PG8 -- A PROJECT'S PDF is served by its store, under its page; a scan stays with the knowledge base.
  * PG9 -- A PRIVATE KEY written in a document keeps it out; one written in a file since its index is shown by no
    search, and a project's file that holds one goes to no index, the knowledge base's included.
  * PG10 -- NOTHING OF THE TEXT IS TAKEN FOR A HEAD: a short page, a number that does not go with the page's.
  * PG11 -- A REFUSED DOCUMENT IS READ ONCE, and owes no rewrite; one whose text another pass swept stays held.
  * PG12 -- A SEARCH NEVER WAITS FOR A READER.
  * PG13 -- THE CARDS: files that cannot be carded hold no other back."""
import io
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mycelium_link_contracts as rs  # noqa: E402
import test_mycelium_vector_contracts as mv  # noqa: E402
import test_project_turn_contracts as tm  # noqa: E402

from opti_oignon.mycelium import pages  # noqa: E402
from opti_oignon.mycelium import store as store_mod  # noqa: E402
from opti_oignon.mycelium.index import Indexer  # noqa: E402
from opti_oignon.mycelium.search import Searcher  # noqa: E402
from opti_oignon.mycelium.store import Store, StoreError  # noqa: E402

BUDGET_S = {
    "test_pg1_the_schema": 5.0,
    "test_pg2_the_sewing": 2.0,
    "test_pg3_a_pdf[pdftotext]": 5.0,
    "test_pg3_a_pdf[pypdf]": 10.0,
    "test_pg4_a_word_file": 5.0,
    "test_pg5_the_index": 6.0,
    "test_pg6_the_reader_is_held": 10.0,
    "test_pg7_reading_holds_no_lock": 5.0,
    "test_pg8_a_projects_pdf": 8.0,
    "test_pg9_a_private_key": 5.0,
    "test_pg9b_a_key_written_since": 6.0,
    "test_pg10_nothing_of_the_text_is_taken_for_a_head": 2.0,
    "test_pg11_a_refused_document_is_read_once": 5.0,
    "test_pg12_a_search_never_waits_for_a_reader": 5.0,
    "test_pg13_the_cards": 5.0,
}

no_engine = tm.no_engine
owned = tm.owned
world = tm.world
chat = tm.chat


def pdf(pages_of_lines):
    """A PDF written by hand: each page its lines, in Helvetica."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages_of_lines:
        drawn = "BT /F1 11 Tf 60 760 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
        objects.append(f"<< /Length {len(drawn)} >>\nstream\n{drawn}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {len(objects)} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, places = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1")
    table = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{at:010d} 00000 n \n".encode() for at in places)
    return out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{table}\n%%EOF\n".encode()


def docx(body, styles=""):
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as held:
        held.writestr("word/document.xml", f"<w:document {ns}><w:body>{body}</w:body></w:document>")
        held.writestr("word/styles.xml", f"<w:styles {ns}>{styles}</w:styles>")
    return out.getvalue()


BATS = pdf([["Bats of the canopy", "Echolocation calls were recorded at night."],
            ["The zanzibar roost held forty animals.", "Their calls rise above ninety kilohertz."]])


def _store(tmp_path, files, name="s"):
    root = tmp_path / name
    root.mkdir()
    for rel, data in files.items():
        (root / rel).write_bytes(data)
    store = Store(tmp_path / f"{name}.myc", lambda p: sqlite3.connect(p, check_same_thread=False))
    return store, root, Indexer(store).index("src", root)


def _stamp(path):
    db = sqlite3.connect(path)
    try:
        return (db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()[0],
                db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'extract'").fetchone()[0])
    finally:
        db.close()


class _Failing:
    """A connection whose statement that starts with ``words`` fails, as on a full disk."""

    def __init__(self, path, words):
        self.db, self.words = sqlite3.connect(path), words

    def execute(self, sql, *args):
        if sql.startswith(self.words):
            raise sqlite3.OperationalError("disk I/O error")
        return self.db.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self.db, name)


def test_pg1_the_schema(tmp_path):
    """PG1 -- a store of 4 cut again, moved by a reader or half moved; an older one not brought to 5; a newer one
    opened -> RED."""
    assert store_mod.SCHEMA_VERSION == 5
    store, root = rs._project(tmp_path)
    parts = store.db.execute("SELECT id, embed_sha, sha256 FROM part ORDER BY id").fetchall()
    assert store.meta("schema") == "5" and rs._edges(store) == rs.EDGES
    path = tmp_path / "proj.myc"

    def back(to):
        db = sqlite3.connect(path)
        for table, since in (("extract", 5), ("link", 4), ("card", 3)):
            if to < since:
                db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute("UPDATE meta SET value = ? WHERE key = 'schema'", (str(to),))
        db.commit()
        db.close()

    store.close()
    back(4)
    held = path.read_bytes()
    reader = Store(path, lambda p: sqlite3.connect(f"file:{p}?mode=ro", uri=True), read_only=True)
    try:
        assert Searcher(reader).search("frobnicate_widgets", 3, stages=("symbols",))
        assert reader.extract("0" * 64, "pdf") is None
    finally:
        reader.close()
    assert path.read_bytes() == held, "reading moved the store"
    for old in (4, 3, 2):
        back(old)
        for stamp in range(old + 1, 6):
            failing = _Failing(path, f"UPDATE meta SET value = '{stamp}'")
            with pytest.raises(sqlite3.OperationalError):
                Store(path, lambda _p, f=failing: f)
            failing.db.close()
            assert _stamp(path) == (str(stamp - 1), 0), "a failed move left its table or its stamp"
        writer = rs._plain(path)
        assert writer.meta("schema") == "5" and _stamp(path) == ("5", 1)
        assert writer.db.execute("SELECT id, embed_sha, sha256 FROM part ORDER BY id").fetchall() == parts
        counts = Indexer(writer).index("oo", root)
        assert counts["recut"] == 0 and rs._edges(writer) == rs.EDGES, (old, counts)
        writer.close()
    other = sqlite3.connect(path)
    other.execute("BEGIN IMMEDIATE")
    try:
        Store(path, lambda p: sqlite3.connect(p, timeout=0.1)).close()      # whole: opened without a lock
    finally:
        other.rollback()
        other.close()
    back(6)
    held = path.read_bytes()
    for read_only in (False, True):
        with pytest.raises(StoreError, match="schema 6"):
            Store(path, sqlite3.connect, read_only=read_only)
    assert path.read_bytes() == held
    (tmp_path / "one").mkdir()
    root, path = mv.schema_1_store(tmp_path / "one")
    second = mv.SecondOpener(path)
    store = Store(path, lambda _p: second)
    try:
        assert second.done and store.meta("schema") == "5" and store.meta("cutter:1") is None
        assert [r[1] for r in store.db.execute("PRAGMA table_info(part)")].count("embed_sha") == 1
        assert Indexer(store).index("oo", root)["recut"] == 1
    finally:
        store.close()


def test_pg2_the_sewing():
    """PG2 -- a running head left in, a cut word left cut, a word's own hyphen lost, a ligature kept, a page lost, or a
    document's line read as a page's mark -> RED."""
    body = [["The infor\u00ad", "mation is speci\ufb01c to end-", "repaired reads and to trans-", "parent work."],
            ["Reads were end-repaired twice, then", "", "", "kept."], ["Nothing more.", "[Page 9]"], ["Last."]]
    tails = [[f"Line {w} of page {p}." for w in "abcdefgh"] for p in ("one", "two", "three", "four")]
    given = ["\n".join([f"Journal of Bats {n}", "", *lines, *tail, "", f" {n + 40} "]) + "\n"
             for n, (lines, tail) in enumerate(zip(body, tails))]
    out = [page.removesuffix("\n" + "\n".join(tail)) for page, tail in zip(pages.sewn(given), tails)]
    assert out[0].split("\n") == ["The information", "is specific to end-repaired", "reads and to transparent",
                                  "work."], out[0]
    assert out[1] == "Reads were end-repaired twice, then\n\nkept." and out[3] == "Last."
    assert out[2] == "Nothing more.\n [Page 9]"
    assert pages.sewn(["One head\ntext", "Other\ntext two"]) == ["One head\ntext", "Other\ntext two"]


@pytest.mark.parametrize("reader", ["pdftotext", "pypdf"])
def test_pg3_a_pdf(monkeypatch, reader):
    """PG3 -- a page unmarked or its lines lost, a scan read as text, a damaged file read as an empty one -> RED."""
    if reader == "pypdf":
        pytest.importorskip("pypdf")
        monkeypatch.setattr(pages.shutil, "which", lambda name: None)
    elif pages.shutil.which("pdftotext") is None:
        pytest.skip("this system has no pdftotext")
    lines = pages.text_of(BATS, "pdf").split("\n")
    assert [line for line in lines if line] == [
        "[Page 1]", "Bats of the canopy", "Echolocation calls were recorded at night.", "[Page 2]",
        "The zanzibar roost held forty animals.", "Their calls rise above ninety kilohertz."], lines
    second = lines.index("[Page 2]") + 1
    assert pages.page_said("a.PDF", lines, 1, 2) == "page 1"
    assert pages.page_said("a.pdf", lines, second, len(lines)) == "page 2"
    assert pages.page_said("a.pdf", lines, 2, len(lines)) == "pages 1-2"
    assert pages.page_said("a.md", lines, 1, 2) == "" == pages.page_said("a.pdf", None, 1, 2)
    assert pages.text_of(pdf([[], []]), "pdf") == ""
    with pytest.raises(pages.Unread):
        pages.text_of(b"%PDF-1.4\x00\x01\x02" * 64, "pdf")


def test_pg4_a_word_file():
    """PG4 -- a heading known by its English id alone, a table lost, a paragraph on one endless line, an archive that
    is no document read as an empty one -> RED."""
    def p(text, style=""):
        return (f'<w:p>{f"<w:pPr><w:pStyle w:val={chr(34)}{style}{chr(34)}/></w:pPr>" if style else ""}'
                f"<w:r><w:t>{text}</w:t></w:r></w:p>")

    styles = '<w:style w:styleId="Titre2"><w:name w:val="heading 2"/></w:style>'
    cells = "".join(f"<w:tc>{c}</w:tc>" for c in (p("Species"), p("Calls") + p("heard")))
    body = p("M\u00e9thode", "Titre2") + p("word " * 120) + f"<w:tbl><w:tr>{cells}</w:tr></w:tbl>" + f"<w:sdt><w:sdtContent>{p('One.')}{p('End.')}</w:sdtContent></w:sdt>"
    lines = pages.text_of(docx(body, styles), "docx").split("\n")
    assert lines[0] == "## M\u00e9thode" and "Species | Calls heard" in lines and lines[-3:] == ["One.", "", "End."], lines
    assert max(map(len, lines)) <= pages.WRAP and " ".join(lines).count("word") == 120
    from opti_oignon.mycelium.chunk import cut

    assert cut("a.docx", lines)[0].symbol.startswith("M\u00e9thode")
    with pytest.raises(pages.Unread):
        pages.text_of(b"PK\x03\x04 not an archive", "docx")


def test_pg5_the_index(tmp_path, monkeypatch):
    """PG5 -- a document left out, read again at a second pass or a search, cited fresh once it changed, or its text
    left in the store once it is gone -> RED."""
    read, real = [], pages.text_of
    monkeypatch.setattr(pages, "text_of", lambda data, kind: read.append(kind) or real(data, kind))
    store, root, counts = _store(tmp_path, {"bats.pdf": BATS, "copy.pdf": BATS, "a.md": b"# A\n\nwords\n"})
    try:
        assert counts["added"] == 3 and 1 <= len(read) <= 2, (counts, read)     # two readers may meet the same bytes
        read.clear()
        assert Indexer(store).index("src", root)["unchanged"] == 3
        searcher = Searcher(store)
        found = searcher.search("zanzibar roost", 5, stages=("lexical",))
        assert {h["path"] for h in found} == {"bats.pdf", "copy.pdf"}
        hit = next(h for h in found if h["path"] == "bats.pdf")
        assert searcher.verify(hit) == "fresh" and "forty animals" in searcher.read(hit) and read == []
        (root / "copy.pdf").unlink()
        Indexer(store).index("src", root)
        assert store.db.execute("SELECT COUNT(*) FROM extract").fetchone() == (1,) and read == []
        (root / "bats.pdf").write_bytes(pdf([["Another text about snails."]]))
        assert Searcher(store).verify(hit) == "modified"
        counts = Indexer(store).index("src", root)
        assert counts["changed"] == 1 and Searcher(store).search("snails", 3, stages=("lexical",))
        assert not Searcher(store).search("zanzibar", 3, stages=("lexical",))
        store.rewrite()
        assert b"zanzibar" not in (tmp_path / "s.myc").read_bytes()
        (root / "bats.pdf").unlink()
        assert Searcher(store).verify(dict(hit)) == "gone"
        store.forget("src")
        assert store.db.execute("SELECT COUNT(*) FROM extract").fetchone() == (0,)
        assert b"snails" not in (tmp_path / "s.myc").read_bytes()
    finally:
        store.close()


def test_pg6_the_reader_is_held(monkeypatch):
    """PG6 -- a reader waited for without end, its output or its memory without bound, or a word of the file on its
    command line -> RED."""
    monkeypatch.setattr(pages, "MAX_TEXT", 100_000)
    began = time.monotonic()
    with pytest.raises(pages.Unread, match="larger"):
        pages._run([sys.executable, "-c", "while True: print('x' * 1000)"], b"")
    monkeypatch.setattr(pages, "TIMEOUT_S", 1.0)
    with pytest.raises(pages.Unread, match="too long"):
        pages._run([sys.executable, "-c", "import time; time.sleep(60)"], b"x" * 5_000_000)
    assert time.monotonic() - began < 8.0
    monkeypatch.setattr(pages, "TIMEOUT_S", 20.0)
    if pages.shutil.which("prlimit"):
        code, _said = pages._run([sys.executable, "-c", "import sys; sys.stdin.read(); bytearray(3 << 30)"], b"")
        assert code != 0, "a reader took more memory than its bound"
    if pages.shutil.which("bwrap") and pages.shutil.which("pdftotext"):
        words = pages._confined(pages.shutil.which("pdftotext"))
        assert "--unshare-all" in words and "--clearenv" in words
        look = ("ls /home /root /etc 2>/dev/null; cat /proc/net/dev 2>/dev/null; env | grep -v '^PWD=\\|^SHLVL=\\|^_='; "
                "exit 0")
        code, said = pages._run([*words[:words.index("--", 2) + 1], "/usr/bin/sh", "-c", look], b"")
        assert (code, said) == (0, b""), said
        with monkeypatch.context() as patched:
            real_which = pages.shutil.which
            patched.setattr(pages.shutil, "which", lambda name: None if name == "bwrap" else real_which(name))
            assert pages._confined(real_which("pdftotext")) is None, "pdftotext run loose"
    started, real = [], pages._run
    monkeypatch.setattr(pages, "_run", lambda argv, data: started.append(argv) or real(argv, data))
    pages.text_of(BATS, "pdf")
    with pytest.raises(pages.Unread):
        pages.text_of(b"zanzibar", "docx")
    assert len(started) >= 2 and not [a for argv in started for a in argv if "zanzibar" in str(a)], started


def test_pg7_reading_holds_no_lock(tmp_path, monkeypatch):
    """PG7 -- the store held while documents are read, or what was read before a pass ended thrown away -> RED."""
    from opti_oignon.mycelium import index as index_mod

    root = tmp_path / "s"
    root.mkdir()
    for n in range(4):
        (root / f"{n}.pdf").write_bytes(b"%d" % n)
    path = tmp_path / "s.myc"
    store = Store(path, lambda p: sqlite3.connect(p, check_same_thread=False))
    read = []

    def text_of(data, kind):
        other = sqlite3.connect(path, timeout=0.1, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
        finally:
            other.close()
        read.append(data)
        if len(read) == 3:
            raise KeyboardInterrupt
        return "[Page 1]\nwords " + data.decode()

    monkeypatch.setattr(pages, "text_of", text_of)
    monkeypatch.setattr(index_mod, "READERS", 1)
    monkeypatch.setattr(index_mod, "DOCUMENTS_AT_ONCE", 1)
    try:
        with pytest.raises(KeyboardInterrupt):
            Indexer(store).index("src", root)
        assert store.db.execute("SELECT COUNT(*) FROM extract").fetchone() == (2,)
        assert Indexer(store).index("src", root)["added"] == 4 and len(read) == 5, read
    finally:
        store.close()


def test_pg8_a_projects_pdf(chat):
    """PG8 -- a project's PDF left to the knowledge base, cited without its page, or a scan lost by both -> RED."""
    project, _added = tm._indexed(chat, {"bats.pdf": BATS})
    ctx = chat.builder.build_context(project.id, "zanzibar roost")
    assert ctx.source == "mycelium" and chat.asked == [], (ctx.source, ctx.said)
    assert "[bats.pdf (page" in ctx.context_text and "forty animals" in ctx.context_text, ctx.context_text
    mixed, _added = tm._indexed(chat, {"bats.pdf": BATS, "scan.pdf": pdf([[]])}, name="mixed")
    ctx = chat.builder.build_context(mixed.id, "zanzibar roost")
    assert "scan.pdf" in ctx.said and chat.asked == [mixed.id], (ctx.said, chat.asked)


def test_pg9_a_private_key(tmp_path):
    """PG9 -- a key printed in a document indexed with it -> RED."""
    dashes = "-" * 5
    key = [f"{dashes}BEGIN PRIVATE KEY{dashes}", "A" * 64, "B" * 64]
    store, _root, counts = _store(tmp_path, {"key.pdf": pdf([key]), "bats.pdf": BATS})
    try:
        assert [r[0] for r in store.db.execute("SELECT path FROM file")] == ["bats.pdf"], counts
        assert store.db.execute("SELECT why FROM extract WHERE body = ''").fetchall() == [("keys",)], "its text kept"
        assert store.db.execute("SELECT COUNT(*) FROM extract").fetchone() == (2,) and counts["keys"] == 1
    finally:
        store.close()


KEY = "-----BEGIN PRIVATE " + "KEY-----\n" + "A" * 64 + "\n"


def test_pg9b_a_key_written_since(chat, tmp_path):
    """PG9 -- a key pasted into an indexed file shown around a passage of it, or a file refused for its key handed to
    the knowledge base -> RED."""
    from opti_oignon.mycelium.tool import widened

    store, root, _counts = _store(tmp_path, {"notes.md": b"# Zanzibar\n\nthe zanzibar plan\n"})
    try:
        (root / "notes.md").write_text("# Zanzibar\n\nthe zanzibar plan\n" + KEY)
        searcher = Searcher(store)
        hits = searcher.search("zanzibar", 3, stages=("lexical",))
        assert hits and all(span["lines"] is None for span in widened(searcher, hits)), "a key shown"
    finally:
        store.close()
    project, added = tm._indexed(chat, {"a.md": b"# A\n\nthe zanzibar plan\n"})
    held = chat.store.add_file(project.id, "keys.md", KEY.encode())
    left = chat.indexer.index_mycelium(project.id)
    assert len(left) == 1 and "private key" in left[0], left
    ctx = chat.builder.build_context(project.id, "zanzibar plan")
    assert ctx.source == "mycelium" and chat.asked == [] and "keys.md" not in ctx.said, (ctx.said, chat.asked)
    assert chat.pc._holds_private_key(KEY) and not chat.pc._holds_private_key("words")
    said = chat.indexer._read_file_content(held.file_path, held.filename)
    assert chat.pc._holds_private_key(said)


def test_pg10_nothing_of_the_text_is_taken_for_a_head():
    """PG10 -- invoices that differ by their numbers alone emptied, or a table's last values lost with the page's number
    -> RED."""
    invoices = [f"Invoice for customer {n}\nConsulting work, month {n}\nTotal: {n * 7} EUR" for n in range(1, 6)]
    assert pages.sewn(invoices) == invoices
    lines = [[f"Line {w} of page {p}." for w in "abcdefgh"] for p in ("one", "two", "three", "four", "five")]
    given = ["\n".join(["Bats of Panama", *said, f"weighed {n}", str(400 - 13 * n * n), str(n + 1)])
             for n, said in enumerate(lines)]
    for n, page in enumerate(pages.sewn(given)):
        assert page.split("\n") == [*lines[n], f"weighed {n}", str(400 - 13 * n * n)], page


def test_pg11_a_refused_document_is_read_once(tmp_path, monkeypatch):
    """PG11 -- a scan, a damaged file or a key's read again at each pass, or a rewrite owed for them; a held document
    dropped because another pass swept its text -> RED."""
    from opti_oignon.mycelium import index as index_mod

    key = pdf([["-----BEGIN PRIVATE " + "KEY-----", "A" * 64]])
    store, root, counts = _store(tmp_path, {"scan.pdf": pdf([[]]), "bad.pdf": b"%PDF-1.4 no", "key.pdf": key,
                                            "bats.pdf": BATS})
    try:
        assert (counts["no_words"], counts["unread"], counts["keys"], counts["added"]) == (1, 1, 1, 1), counts
        store.rewrite()
        read, real = [], pages.text_of
        monkeypatch.setattr(pages, "text_of", lambda data, kind: read.append(kind) or real(data, kind))
        assert Indexer(store).index("src", root)["no_words"] == 1
        assert read == [] and store.meta("rewrite") is None, (read, store.meta("rewrite"))
        (root / "bats.pdf").write_bytes(pdf([["Other words of the zanzibar roost."]]))
        real_read = index_mod.Indexer._read_documents

        def swept(self, *args):
            failed = real_read(self, *args)
            self.store.orphan_extracts()        # another source's pass, between the reading and this one
            self.store.db.commit()
            return failed

        with monkeypatch.context() as patched:
            patched.setattr(index_mod.Indexer, "_read_documents", swept)
            counts = Indexer(store).index("src", root)
        assert counts["removed"] == 0 and counts["unreadable"] == 1 and "unread" in counts, counts
        assert store.db.execute("SELECT COUNT(*) FROM file").fetchone() == (1,)
        assert Indexer(store).index("src", root)["changed"] == 1
        monkeypatch.setattr(pages, "READER", 2)
        read.clear()
        counts = Indexer(store).index("src", root)
        assert counts["recut"] == 1 and len(read) == 4, (counts, read)
        hit = Searcher(store).search("zanzibar", 1, stages=("lexical",))[0]
        assert Searcher(store).verify(hit) == "fresh"
    finally:
        store.close()


def test_pg12_a_search_never_waits_for_a_reader(tmp_path, monkeypatch):
    """PG12 -- a document changed since its index read by the search that meets it -> RED."""
    from opti_oignon.mycelium.tool import widened

    store, root, _counts = _store(tmp_path, {"bats.pdf": BATS})
    try:
        (root / "bats.pdf").write_bytes(pdf([["Other words."]]))
        monkeypatch.setattr(pages, "text_of", lambda *a: pytest.fail("a reader started in a search"))
        searcher = Searcher(store)
        spans = widened(searcher, searcher.search("zanzibar", 3, stages=("lexical",)))
        assert spans and all(s["state"] == "modified" and s["lines"] is None for s in spans), spans
    finally:
        store.close()


def test_pg13_the_cards(tmp_path):
    """PG13 -- files that cannot be read holding the others from their card for good -> RED."""
    import types

    from opti_oignon.mycelium import cards

    store, root, _counts = _store(tmp_path, {"a.md": b"# A\n\nwords\n", "b.md": b"# B\n\nwords\n",
                                             "z.pdf": BATS})
    asked = []
    asker = types.SimpleNamespace(ask=lambda prompt, *a, **k: asked.append(prompt) or "It holds notes.")
    try:
        (root / "a.md").write_text("changed")
        (root / "b.md").write_text("changed")
        settings = types.SimpleNamespace(model="m", timeout_s=1, per_pass=1)
        counts = cards.write(store, settings, asker=asker)
        assert counts["passed"] == 2 and len(asked) == 1 and "zanzibar" in asked[0], (counts, asked)
    finally:
        store.close()
