"""The Mycelium's store: one SQLite file per corpus, opened through ``db_utils.safe_connect`` (SQLCipher under the
platform's key; refused in plaintext in Bulbe), or through the ``connect`` a caller hands in -- never a connection of
the store's own making.

Tables: ``source`` (a corpus: its name, root, kind, sensitivity), ``file`` (path, size, mtime_ns, sha256 of the
content, language, the first sentence it opens on), ``part`` (kind, symbol, lines, sha256 of its text and of the
text it is embedded as), ``vector`` (by the text embedded and the encoder: parts that embed the same text share one;
float16 unit vectors), ``fts`` (FTS5 without content: the index keeps tokens, never the text, which stays in the
source and is read again by path and lines), ``symbol`` (what a part defines), ``ref`` (what a part names: the
links between parts are ``ref`` joined to ``symbol``, so a removed part leaves no link behind), ``episode`` (each
indexing pass, and what it did), ``card`` (schema 3: a file's card for the map, two sentences a model wrote of it and
the store checked -- ``cards.py`` --, with the file's sha256 it was written from; it goes with its file, and with its
text when the file changes).

What the store keeps of a source, then, is not its text -- a PDF's or a Word file's aside, whose lines are nowhere else
(``extract``, ``pages.py``: kept whole, under the store's own encryption, gone with the file) -- but: each file's first sentence (its module docstring's, or
its heading's), a file's card when one was written (a model's two sentences on what the file does, each name they
give found in the file), which file of a source links to which (two ids and a count, ``links.py``), a Markdown section's heading path, the names a part defines and names, and the index's tokens with
their positions -- from which a part's stemmed words could be read again in order --, and each part's vector, from
which a model built for it can guess much of the text it was embedded from. The index keeps no text, but a
deleted row is only marked until its segment is merged, and freed pages are zeroed (``PRAGMA secure_delete``): after
a pass that removes a file the index is merged by a bounded number of pages (``Store.purge``; whole when None).
Even merged, the copies of rows the tables moved while they were written -- a removed or changed file's old names
and words among them -- stay in their pages' free space, which ``secure_delete`` never zeroes, until the file is
rewritten: ``Store.rewrite`` merges the index whole and rewrites the file (``VACUUM``). A pass that changed, renamed
or removed a file, and a forgetting, owe a rewrite in their own transaction (``meta``); a forgetting does it at once,
the owner's route after its pass -- the library's pass alone leaves it owed. It stays owed until one runs to its
end; a recut, which drops no word the store does not hold again, owes none.

A store written by a newer schema is refused by name, and so is a database of another kind (tables, no store's meta
table: never stamped); a store cut by another version of the cutter is cut again at the next pass, and so is a store
of schema 1 (its parts had no embedded text yet). A store of schema 2 is read as it is (it holds no card) and moved to
3 when opened to write, the ``card`` table added and nothing else touched; a store of schema 3 is read as it is (it
holds no link) and moved to 4 when opened to write, the ``link`` table added and nothing else touched; one of 4, to 5
in the same way, the ``extract`` table added. The active encoder's card is kept in ``meta``: the dense stage
reads its vectors, and only its, until another encoder covers every part. An episode holds counts, the meta table
its own keys: neither takes a source's words. One pass at a time writes: in this process under ``lock``, and across
connections and processes by the write lock each pass takes at its start (``begin``), before it reads what it will
change; a store another connection writes refuses it by name (``StoreBusy``). Opening a store at this schema to write
takes no lock and writes nothing. A store is written in the rollback journal: one left in WAL by another program is
brought back to it when opened to write, and one another connection holds in WAL is refused by name."""
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 5
# The oldest schema this code reads as it is: a store of 2 holds no card, and is read so (moved to 3 when written).
READ_FROM = 2
# A file's card for the map (``cards.py``): two sentences a model wrote, each name they give checked against the file,
# the sentences that failed counted (``dropped``); ``sha256`` the file's when the card was written (the map shows a
# card only while it is the file's: the index pass that changes a file removes its card); it goes with its file.
# A source's network (``links.py``): a file that names, resolved through its imports, what another file of the same
# source defines, with the count of its parts that do; the edge goes with either of its files.
LINK_TABLE = """
CREATE TABLE IF NOT EXISTS link(
  src INTEGER NOT NULL REFERENCES file(id) ON DELETE CASCADE, dst INTEGER NOT NULL REFERENCES file(id) ON DELETE CASCADE,
  evidence INTEGER NOT NULL CHECK (evidence > 0), PRIMARY KEY(src, dst), CHECK (src != dst)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS link_dst ON link(dst);
"""
# A document's text as its reader gave it (``pages.py``), by the sha256 of its file: read once, then cut, embedded,
# shown and checked from here; it goes with the last file that holds those bytes. A document refused (``why``: no word,
# damaged, a private key in it) has a row with no text, so that it is not read again at each pass.
EXTRACT_TABLE = """
CREATE TABLE IF NOT EXISTS extract(
  sha256 TEXT NOT NULL, kind TEXT NOT NULL, reader INTEGER NOT NULL, body TEXT NOT NULL,
  why TEXT NOT NULL, PRIMARY KEY(sha256, kind));
"""
CARD_TABLE = """
CREATE TABLE IF NOT EXISTS card(
  file INTEGER PRIMARY KEY REFERENCES file(id) ON DELETE CASCADE, sha256 TEXT NOT NULL, model TEXT NOT NULL,
  text TEXT NOT NULL, dropped INTEGER NOT NULL, at TEXT NOT NULL);
"""
TOKENIZE = "porter unicode61 remove_diacritics 2 tokenchars '_'"
SENSITIVITIES = ("public", "private", "secret")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS source(
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, root TEXT NOT NULL, kind TEXT NOT NULL,
  sensitivity TEXT NOT NULL CHECK (sensitivity IN {SENSITIVITIES!r}), generation INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS file(
  id INTEGER PRIMARY KEY, source INTEGER NOT NULL REFERENCES source(id) ON DELETE CASCADE, path TEXT NOT NULL,
  size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL, lang TEXT NOT NULL,
  generation INTEGER NOT NULL, module_doc TEXT NOT NULL DEFAULT '', UNIQUE(source, path));
CREATE INDEX IF NOT EXISTS file_sha ON file(sha256);
CREATE TABLE IF NOT EXISTS part(
  id INTEGER PRIMARY KEY, file INTEGER NOT NULL REFERENCES file(id) ON DELETE CASCADE, kind TEXT NOT NULL,
  symbol TEXT NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL, sha256 TEXT NOT NULL,
  embed_sha TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS part_file ON part(file);
CREATE INDEX IF NOT EXISTS part_embed ON part(embed_sha);
CREATE TABLE IF NOT EXISTS vector(
  embed_sha TEXT NOT NULL, encoder TEXT NOT NULL, dim INTEGER NOT NULL, data BLOB NOT NULL,
  PRIMARY KEY(embed_sha, encoder));
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(path, body, words, said, content='', contentless_delete=1,
  tokenize="{TOKENIZE}");
CREATE TABLE IF NOT EXISTS symbol(
  part INTEGER NOT NULL REFERENCES part(id) ON DELETE CASCADE, name TEXT NOT NULL, qualname TEXT NOT NULL,
  kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS symbol_name ON symbol(name);
CREATE INDEX IF NOT EXISTS symbol_part ON symbol(part);
CREATE TABLE IF NOT EXISTS ref(
  part INTEGER NOT NULL REFERENCES part(id) ON DELETE CASCADE, name TEXT NOT NULL, kind TEXT NOT NULL,
  module TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ref_name ON ref(name);
CREATE INDEX IF NOT EXISTS ref_part ON ref(part);
CREATE TABLE IF NOT EXISTS episode(
  id INTEGER PRIMARY KEY, at TEXT NOT NULL, action TEXT NOT NULL, source INTEGER, detail TEXT NOT NULL);
{CARD_TABLE}{LINK_TABLE}{EXTRACT_TABLE}"""


class StoreError(RuntimeError):
    """The store cannot be used as asked."""


def written_now(exc):
    """Whether a store did not answer because a pass writes it (SQLite's lock, waited for by the connection)."""
    said = str(exc).lower()
    return "database is locked" in said or "database table is locked" in said


class StoreBusy(StoreError):
    """Another connection or process writes the store: a pass is refused rather than interleaved."""


class StoreDamaged(StoreError):
    """A store whose pages, read with what opens it, are not a database's any more."""


def ill_of(exc):
    """What ``exc``, met opening or reading a store, says of its file: "damaged", its pages were read and are no
    database's; "sealed", its first page could not be read -- a wrong key, a file not encrypted, or a damage there,
    which look alike --; None, anything else (held by a writer, an error of the disk, another schema). Read from the
    drivers' own errors alone: a message of ours holds the store's path, which may spell anything."""
    said = None
    while exc is not None:
        if isinstance(exc, StoreDamaged) or (isinstance(exc, sqlite3.DatabaseError) and "malformed" in str(exc)):
            return "damaged"
        if isinstance(exc, sqlite3.DatabaseError) and "not a database" in str(exc):
            said = "sealed"
        exc = exc.__cause__
    return said


def can_open_sealed():
    """Whether this process holds what opens an encrypted store."""
    from .. import db_encryption

    return bool(db_encryption.SQLCIPHER_AVAILABLE and db_encryption._get_db_encryption_key())


def _safe_connect(path, read_only=False):
    from opti_oignon.db_utils import safe_connect

    if read_only:
        return safe_connect(path, check_same_thread=False, read_only=True)
    return safe_connect(path, check_same_thread=False)


# The tables a store makes, the full-text index's own included: a database holding any other is not a store.
OWN_TABLES = {"meta", "source", "file", "part", "symbol", "ref", "episode", "vector", "fts", "fts_config",
              "fts_data", "fts_docsize", "fts_idx", "card", "link", "extract"}
# The tables a store at this schema holds (the full-text index's own aside): one missing is made at the next opening.
MADE = {"meta", "source", "file", "part", "vector", "fts", "symbol", "ref", "episode", "card", "link", "extract"}
# The meta table's keys: the schema, the vectors' count of changes, the active encoder's card and a rewrite owed, and
# per source the cutter that cut it, the header its texts are embedded with, when its last pass began, the version
# of the resolution its links were computed by, and of the reader its documents were read by.
META_KEY = re.compile(r"(schema|vectors|encoder|rewrite|cutter:\d+|header:\d+|pass:\d+|links:\d+|pages:\d+|born)\Z")
# The memory a pass's own pages may take before they are written: up to there, whoever reads the store meanwhile reads
# it as it was before the pass, and waits for its commit alone; past it, SQLite holds the readers off until the end.
SPILL_BYTES = 256 * 1024 * 1024
# The longest value the meta table keeps: the active encoder's card, as stored (``encoder_value``), is the longest.
MAX_VALUE = 4096


def encoder_value(key, card):
    """The active encoder as the meta table keeps it."""
    return json.dumps({"key": key, "card": card}, sort_keys=True)


def owed_mark():
    """A rewrite owed, as the meta table keeps it under ``rewrite``: each marking its own value, so a rewrite clears
    only the marking it read before it ran (``Store.rewrite``), never one a pass made meanwhile."""
    return f"owed {secrets.token_hex(8)}"


class Store:
    def __init__(self, path, connect=None, read_only=False):
        """The store at ``path``, made when new; with ``read_only``, an existing store read and nothing written --
        opened through the platform's read-only connection (or ``connect``, which must open it so), no table made,
        no stamp, no migration: a missing file, a newer schema, a schema-1 store and a database of another kind are
        refused by name, left as they were."""
        self.path = str(path)
        self.read_only = read_only
        self.lock = threading.RLock()
        # The vectors' matrices the searchers of this store read, by the sensitivities and the sources read:
        # (generation, encoder, part ids, matrix), read again when the generation moves (``search.Searcher._matrix``).
        self.matrices = {}
        if read_only:
            if not os.path.isfile(self.path):
                raise StoreError(f"no store at {self.path}")
            try:
                self.db = connect(self.path) if connect else _safe_connect(self.path, read_only=True)
            except Exception as exc:  # noqa: BLE001 - a wrong key, a hot journal, a file sealed otherwise: said
                raise StoreError(f"{self.path} cannot be opened to be read: {exc}") from exc
            try:
                self._readable()
            except BaseException:
                self.db.close()
                raise
            return
        self.db = (connect or _safe_connect)(self.path)
        try:
            self._opened_to_write()
        except BaseException:
            self.db.close()
            raise

    def _opened_to_write(self):
        """The store made when new, moved from schema 1, brought back to the rollback journal; one at this schema is
        opened and nothing written, no lock taken."""
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA secure_delete = ON")
        page = int(self.db.execute("PRAGMA page_size").fetchone()[0])
        self.db.execute(f"PRAGMA cache_spill = {SPILL_BYTES // page}")
        held = self._version()
        if held is not None and held > SCHEMA_VERSION:
            raise StoreError(f"the store is at schema {held}, this code reads {SCHEMA_VERSION} and before")
        tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if held is None and tables - OWN_TABLES:
            raise StoreError(f"{self.path} holds tables a store does not make ({', '.join(sorted(tables - OWN_TABLES))}"
                             f"): not a Mycelium store, left untouched")
        self._rollback_journal()
        if held == 1:
            # Schema 1 had no embedded text: the column comes, and every source is cut again at its next pass; in
            # one transaction with the new stamp, so a crash leaves schema 1 whole, and the schema read again inside
            # it, so a store another opener moved meanwhile is not moved twice.
            self.db.execute("BEGIN IMMEDIATE")
            if self._version() == 1:
                self.db.execute("ALTER TABLE part ADD COLUMN embed_sha TEXT NOT NULL DEFAULT ''")
                self.db.execute("DELETE FROM meta WHERE key LIKE 'cutter:%'")
                self.db.execute("UPDATE meta SET value = '2' WHERE key = 'schema'")
            self.db.commit()
        if held in (1, 2):
            # Schema 2 had no cards: the table comes, nothing else is touched; in one transaction with the new stamp,
            # the schema read again inside it, as from 1.
            self.db.execute("BEGIN IMMEDIATE")
            if self._version() == 2:
                self.db.execute(CARD_TABLE.strip())
                self.db.execute("UPDATE meta SET value = '3' WHERE key = 'schema'")
            self.db.commit()
        if held in (1, 2, 3):
            # Schema 3 had no links: the table comes, and every source's links are computed at its next pass (no
            # version of them kept); in one transaction with the new stamp, the schema read again inside it, as from 2.
            self.db.execute("BEGIN IMMEDIATE")
            if self._version() == 3:
                for statement in LINK_TABLE.strip().split(";"):
                    if statement.strip():
                        self.db.execute(statement.strip())
                self.db.execute("DELETE FROM meta WHERE key LIKE 'links:%'")
                self.db.execute("UPDATE meta SET value = '4' WHERE key = 'schema'")
            self.db.commit()
        if held in (1, 2, 3, 4):
            # Schema 4 kept no document's text: the table comes, nothing else is touched; in one transaction with the
            # new stamp, the schema read again inside it, as from 3.
            self.db.execute("BEGIN IMMEDIATE")
            if self._version() == 4:
                self.db.execute(EXTRACT_TABLE.strip())
                self.db.execute("UPDATE meta SET value = '5' WHERE key = 'schema'")
            self.db.commit()
        if held == SCHEMA_VERSION and not MADE - tables:
            return      # a store at this schema holds its tables and its stamp: nothing to write
        # A new store, or one moved here, or one at this schema that lacks a table (a process ended between its last
        # move's commit and the tables below): each table it lacks made, only if missing, and its stamp.
        # (A store of schema 1 whose move stopped at 2 or 3 never had the vectors' table.)
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
        if held is None:
            self.db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('born', ?)", (secrets.token_hex(8),))
        self.db.commit()

    def _rollback_journal(self):
        """A store is written in the rollback journal: one left in WAL by another program is brought back to it (its
        -wal and -shm go with its last connection); one another connection holds open in WAL cannot be, and is
        refused by name, left as it is."""
        mode = str(self.db.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        if mode != "wal":
            return
        try:
            mode = str(self.db.execute("PRAGMA journal_mode = DELETE").fetchone()[0]).lower()
        except Exception as exc:  # noqa: BLE001 - the drivers' error classes differ; the message says which
            raise StoreError(f"{self.path} is in WAL mode and another connection holds it open: a store is written in "
                             f"the rollback journal only, left as it is ({exc})") from exc
        if mode == "wal":
            raise StoreError(f"{self.path} is in WAL mode and another connection holds it open: a store is written in "
                             f"the rollback journal only, left as it is")

    @classmethod
    def at(cls, path, read_only=False):
        """The store at ``path``, as ``Store(path, read_only=read_only)``: the package makes a Mycelium store through
        this. The garden's census of its own store (AF13 of tests/test_allium_surface_contracts.py) counts every call
        spelled ``Store(...)`` in the package as the garden's, and this class is another: so spelled, the census stays
        closed and exact."""
        return cls(path, read_only=read_only)

    def _readable(self):
        """A store opened read-only: refused unless it is one this code reads as it is."""
        held = self._version()
        if held is None:
            raise StoreError(f"{self.path} has no schema stamp: not a Mycelium store, left untouched")
        if held > SCHEMA_VERSION:
            raise StoreError(f"the store is at schema {held}, this code reads {SCHEMA_VERSION} and before")
        if held < READ_FROM:
            raise StoreError(f"the store is at schema {held}: it is read once a pass has written it again")
        tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if tables - OWN_TABLES or "source" not in tables:
            raise StoreError(f"{self.path} holds tables a store does not make, or lacks its own: not a Mycelium "
                             f"store, left untouched")

    def _version(self):
        try:
            row = self.db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
        except Exception as exc:  # noqa: BLE001 - the drivers' error classes differ; the message says which
            if "no such table" in str(exc):
                return None     # a new file: no meta table yet
            raise StoreError(f"the store's schema cannot be read: {exc}") from exc
        return int(row[0]) if row else None

    def meta(self, key, value=None):
        """The value kept under ``key``, one of the store's own keys (``META_KEY``); with ``value`` (short), that
        value kept."""
        if not META_KEY.match(str(key)):
            raise StoreError(f"{key!r} is not a key the store keeps")
        if value is not None and len(str(value)) > MAX_VALUE:
            raise StoreError(f"the value under {key!r} is longer than a store's setting")
        if value is not None:
            self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))
            return str(value)
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def purge(self, pages=None):
        """The full-text index merged -- by at most ``pages`` pages, even with few segments, or whole when None --,
        so what was deleted from the merged segments is gone from their pages, not only marked."""
        if pages is None:
            self.db.execute("INSERT INTO fts(fts) VALUES ('optimize')")
        else:
            self.db.execute("INSERT INTO fts(fts, rank) VALUES ('merge', ?)", (-int(pages),))

    def close(self):
        self.db.close()

    def share_matrices(self, held):
        """The matrices its searchers read kept in ``held``, which outlives this connection."""
        self.matrices = held

    def check(self):
        """Every page of the file read: a StoreError says the first that is not a database's any more."""
        found = self.db.execute("PRAGMA quick_check(1)").fetchone()[0]
        if found != "ok":
            raise StoreDamaged(f"{self.path} is damaged: {found}")

    def begin(self):
        """The store's write lock taken now (``BEGIN IMMEDIATE``), before a pass reads what it will change: a store
        another connection or process writes refuses it, once the connection's wait is over (``StoreBusy``), nothing
        written."""
        try:
            self.db.execute("BEGIN IMMEDIATE")
        except Exception as exc:  # noqa: BLE001 - the drivers' error classes differ; the message says which
            if "locked" in str(exc) or "busy" in str(exc):
                raise StoreBusy(f"another pass writes the store {self.path}: try again once it ends") from exc
            raise

    def rewrite(self):
        """The index merged whole and the file rewritten (``VACUUM``), so what was deleted leaves the store's bytes:
        the pages a deleted row leaves are zeroed, but the copies of rows the tables moved while they were written stay
        in their pages' free space until the file is rewritten. True once done; False when it failed -- a full disk,
        a statement still running on the connection, another connection holding the store between the merge and the
        rewrite --, said in the log. The rewrite is owed in the store's meta (``rewrite``, ``owed_mark``) by the very
        transaction that dropped the rows -- a pass that changed, renamed or removed a file, a forgetting --, and stays
        owed until a rewrite has run to its end: one that fails, or a process that ends before it does, leaves it owed
        (the owner's route does it at its next pass). A rewrite clears only the marking it read just before it ran:
        a pass that dropped rows after that leaves its own. Under the lock."""
        with self.lock:
            try:
                self.purge(None)
                self.db.commit()
                held = self.meta("rewrite")
                self.db.execute("VACUUM")
            except Exception as exc:  # noqa: BLE001 - what was deleted stays in the pages until a rewrite succeeds
                self.db.rollback()
                logger.warning("mycelium: the store was not merged and rewritten, what was deleted stays in its pages "
                               "until it is (%s)", exc)
                return False
            if held is None:
                return True
            try:
                self.db.execute("DELETE FROM meta WHERE key = 'rewrite' AND value = ?", (held,))
                self.db.commit()
            except Exception as exc:  # noqa: BLE001 - done, but still owed: the next pass does it again, no harm
                self.db.rollback()
                logger.warning("mycelium: the store was rewritten and its rewrite stays owed (%s)", exc)
            return True

    def sources_back(self, rows):
        """The sources another store told, (name, root, kind, sensitivity) each, named in this one with no file of
        theirs: what was secret is secret before its next pass."""
        for name, root, kind, sensitivity in rows:
            self.source(name, root, kind, sensitivity)

    def source(self, name, root, kind="folder", sensitivity=None, commit=True):
        """The id of the source ``name``, made if new (private unless a sensitivity is named); a known name keeps its
        root and its kind, and its sensitivity unless another is named -- taken then at once: its generation moves,
        so no reader keeps what it allowed before; marked secret, it loses its file cards and its links at once, a rewrite
        owed, and its links are computed again at its first pass once it is not secret. A pass
        asks it inside its own transaction (``commit`` False)."""
        with self.lock:     # the row and the commit wait for a pass that holds the store
            if sensitivity is not None and sensitivity not in SENSITIVITIES:
                raise StoreError(f"sensitivity is one of {', '.join(SENSITIVITIES)}, not {sensitivity!r}")
            row = self.db.execute("SELECT id, root, kind, sensitivity FROM source WHERE name = ?", (name,)).fetchone()
            if row:
                if row[1] != str(root):
                    raise StoreError(f"source {name!r} is rooted at {row[1]}, not {root}")
                if row[2] != kind:
                    raise StoreError(f"source {name!r} is a {row[2]} source, not a {kind} one")
                if sensitivity is not None and row[3] != sensitivity:
                    self.db.execute("UPDATE source SET sensitivity = ?, generation = generation + 1 WHERE id = ?",
                                    (sensitivity, row[0]))
                    if sensitivity == "secret":
                        # A secret source is never carded: its cards go now, their text owing a rewrite (264).
                        dropped = self.db.execute("DELETE FROM card WHERE file IN (SELECT id FROM file WHERE "
                                                  "source = ?)", (row[0],)).rowcount
                        # Nor linked: its links go now, owing a rewrite too, their version with them.
                        dropped += self.db.execute("DELETE FROM link WHERE src IN (SELECT id FROM file WHERE "
                                                   "source = ?)", (row[0],)).rowcount
                        self.db.execute("DELETE FROM meta WHERE key = ?", (f"links:{row[0]}",))
                        if dropped:
                            self.meta("rewrite", owed_mark())
                    if commit:
                        self.db.commit()
                return row[0]
            cur = self.db.execute("INSERT INTO source(name, root, kind, sensitivity) VALUES (?, ?, ?, ?)",
                                  (name, str(root), kind, sensitivity or "private"))
            if commit:
                self.db.commit()
            return cur.lastrowid

    def forget(self, name):
        """The source ``name`` forgotten, in one transaction under the lock, the store's write lock taken at its start
        (``begin``: a store another connection writes refuses it, nothing forgotten): its parts' tokens, its row (its
        files, parts, names and references go with it), the vectors no part embeds any more, its own settings and
        episodes; an episode 'forget' with its counts. Then the store is rewritten (``rewrite``), so its words leave
        the store's bytes. The vectors' count of changes moves even when no vector went: the generation never comes
        back to a value read before, though SQLite may give a name indexed again the same id. An unknown name is
        refused. Returns the counts and ``merged``: False when the rewrite failed, said in the log -- the source is
        forgotten, its words stay in the bytes until a rewrite succeeds, owed from the forgetting's own transaction.
        A reader in the middle of a statement when the forgetting commits makes it wait, then fail with the driver's
        error (locked), nothing forgotten. In a store kept in plaintext, the rollback journals of both hold the
        forgotten words, and are removed, not overwritten."""
        with self.lock:
            self.begin()
            try:
                row = self.db.execute("SELECT id FROM source WHERE name = ?", (name,)).fetchone()
                if row is None:
                    raise StoreError(f"no source named {name!r} in this store")
                source = row[0]
                parts = [r[0] for r in self.db.execute(
                    "SELECT p.id FROM part p JOIN file f ON f.id = p.file WHERE f.source = ?", (source,))]
                files = self.db.execute("SELECT COUNT(*) FROM file WHERE source = ?", (source,)).fetchone()[0]
                self.db.executemany("DELETE FROM fts WHERE rowid = ?", [(i,) for i in parts])
                self.db.execute("DELETE FROM source WHERE id = ?", (source,))
                self.db.executemany("DELETE FROM meta WHERE key = ?",
                                    [(f"{kind}:{source}",) for kind in ("cutter", "header", "pass", "links", "pages")])
                self.db.execute("DELETE FROM episode WHERE source = ?", (source,))
                vectors = self.orphan_vectors()
                self.orphan_extracts(refused=True)
                self.vectors_changed()
                counts = {"files": files, "parts": len(parts), "vectors": vectors}
                self.episode("forget", None, counts)
                self.meta("rewrite", owed_mark())   # until the rewrite below runs to its end
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
            counts["merged"] = self.rewrite()
            return counts

    def sources(self):
        return [dict(zip(("id", "name", "root", "kind", "sensitivity", "generation"), row))
                for row in self.db.execute("SELECT id, name, root, kind, sensitivity, generation FROM source")]

    def episode(self, action, source, detail):
        """A pass's record: its action and its counts -- numbers only, never a source's words."""
        if not isinstance(detail, dict) or not all(isinstance(k, str) and type(v) in (int, float, bool)
                                                   for k, v in detail.items()):
            raise StoreError("an episode holds counts (numbers), never text")
        self.db.execute("INSERT INTO episode(at, action, source, detail) VALUES (?, ?, ?, ?)",
                        (time.strftime("%Y-%m-%dT%H:%M:%S"), action, source, json.dumps(detail, sort_keys=True)))

    def episodes(self, source=None, limit=20):
        rows = self.db.execute("SELECT id, at, action, source, detail FROM episode WHERE ? IS NULL OR source = ? "
                               "ORDER BY id DESC LIMIT ?", (source, source, limit)).fetchall()
        return [{"id": r[0], "at": r[1], "action": r[2], "source": r[3], "detail": json.loads(r[4])} for r in rows]

    def drop_parts(self, file_id):
        """Every part of a file, its tokens, symbols and references (its vectors stay while another part embeds the
        same text: ``orphan_vectors``)."""
        ids = [r[0] for r in self.db.execute("SELECT id FROM part WHERE file = ?", (file_id,))]
        self.db.executemany("DELETE FROM fts WHERE rowid = ?", [(i,) for i in ids])
        self.db.execute("DELETE FROM part WHERE file = ?", (file_id,))

    def orphan_vectors(self):
        """Vectors no part embeds any more: dropped."""
        dropped = self.db.execute("DELETE FROM vector WHERE embed_sha NOT IN (SELECT embed_sha FROM part)").rowcount
        if dropped:
            self.vectors_changed()
        return dropped

    def _extract(self, column, sha, kind):
        from .pages import READER

        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'extract'").fetchone():
            return None         # a store of schema 4, read as it is
        row = self.db.execute(f"SELECT {column} FROM extract WHERE sha256 = ? AND kind = ? AND reader = ?",
                              (sha, kind, READER)).fetchone()
        return None if row is None else row[0]

    def extract_state(self, sha, kind):
        """What is known of a document whose file has this sha256, its text left where it is: '' its text is kept, why
        it was refused, or None -- never read, or by another version of the reader."""
        return self._extract("why", sha, kind)

    def extract(self, sha, kind):
        """The text kept of a document whose file has this sha256, or None: refused or never read."""
        return self._extract("body", sha, kind) if self.extract_state(sha, kind) == "" else None

    def keep_extract(self, sha, kind, body, why=""):
        from .pages import READER

        self.db.execute("INSERT OR REPLACE INTO extract(sha256, kind, reader, body, why) VALUES (?, ?, ?, ?, ?)",
                        (sha, kind, READER, "" if why else body, why))

    def orphan_extracts(self, refused=False):
        """The texts of documents no source holds any more: dropped, a rewrite owed for their words; with ``refused``,
        the rows of refused documents too, which hold none."""
        dropped = self.db.execute("DELETE FROM extract WHERE why = '' AND sha256 NOT IN (SELECT sha256 FROM file)"
                                  ).rowcount
        if refused:
            self.db.execute("DELETE FROM extract WHERE why != ''")
        if dropped:
            self.meta("rewrite", owed_mark())
        return dropped

    def vectors_changed(self):
        """A vector written or dropped: readers that hold a matrix read it again."""
        self.meta("vectors", int(self.meta("vectors") or 0) + 1)

    def generation(self):
        """A value that changes whenever a part, a vector, a source's sensitivity or the active encoder changes:
        each source's own generation (a sum could be met again by two sources moving), the vectors' count of
        changes, the encoder's card."""
        sources = tuple(self.db.execute("SELECT id, generation, sensitivity FROM source ORDER BY id"))
        return sources, self.meta("vectors"), self.meta("encoder")

    def mark(self):
        """What this store was given when it was made, another's never the same; None for one made before."""
        row = self.db.execute("SELECT value FROM meta WHERE key = 'born'").fetchone()
        return row[0] if row else None

    def active_encoder(self):
        """{key, card} of the encoder whose vectors the dense stage reads, or None."""
        held = self.meta("encoder")
        return json.loads(held) if held else None

    def activate(self, key, card):
        """The encoder kept under ``key`` becomes the one read; every other encoder's vectors go."""
        self.meta("encoder", encoder_value(key, card))
        self.db.execute("DELETE FROM vector WHERE encoder != ?", (key,))
        self.vectors_changed()

    def stats(self):
        def one(query):
            return self.db.execute(query).fetchone()[0]

        return {"sources": one("SELECT COUNT(*) FROM source"), "files": one("SELECT COUNT(*) FROM file"),
                "parts": one("SELECT COUNT(*) FROM part"), "vectors": one("SELECT COUNT(*) FROM vector"),
                "symbols": one("SELECT COUNT(*) FROM symbol"),
                "refs": one("SELECT COUNT(*) FROM ref"), "episodes": one("SELECT COUNT(*) FROM episode")}
