"""Indexing a source into the Mycelium's store: never everything again, only what changed.

A pass lists the source's files (what git's index tracks for a repository, read from the index file itself
(``tracked``), never a process; else a walk; a ``data/`` never; a symbolic link, or a path that resolves outside the
source's root, never), and for each: the same size and mtime_ns -> untouched; else its sha256: the same -> only its
times are kept; a file gone whose sha256 shows up under a new path -> renamed (its row kept, cut again under its new
name); not text any more -> removed; else cut again (``chunk.cut``), its old parts dropped and the new ones written
with their tokens, definitions and references. A store cut by another version of the cutter cuts every file again.
The pass is one episode, written with what it did and how long it took.

A source that is not a folder -- the onion's Cellar, notes, an archive -- is indexed the same way from
``{doc_id: text}`` (``index_documents``), its citations checked through the reader it leaves behind, which serves a
document's text only while the store holds that document as it was given.

A PDF or a Word file is read into lines first (``pages.py``), before the pass and outside its lock; its text is kept
in the store by the file's sha256, and the pass, the vectors and the citations read it there.

Each pass, of a folder or of documents, takes the store's write lock at its start (``Store.begin``), before it reads
the files and the generation it will change: a store another connection or process writes refuses it by name.

Vectors are a pass of their own (``embed``), after the index: the parts whose embedded text has no vector under
the encoder, read again from their source (a part whose lines changed since is left to the next index pass),
embedded the shortest first, each batch written as it comes -- unless its text left the store while the engine
answered. The store's lock is held to plan the pass and to write each batch, never while the engine answers. A
pass held by the governor, or one whose encoder is missing or fails, keeps what it wrote and says so in its
episode (a flag; why, in the log and ``vector_status``); the next one takes up the rest. While another encoder is
read, the encoder becomes the one the search reads once a pass leaves no part without a vector under it; then the
other encoder's vectors go. On a store with no encoder read, it becomes the one read once it covers some part and
no part lacks a vector but the texts the engine refused in that pass (counted)."""
import hashlib
import logging
import os
import re
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import links, pages
from . import vectors as vector_seams
from .chunk import CHUNKER_VERSION, body_of, cut, language, lines_of, module_doc
from .lexis import subwords
from .store import StoreBusy, owed_mark
from .tracked import tracked_files
from .vectors import EncoderMissing, Held, embedded_text, text_sha, to_blob

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

SKIP_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".woff", ".woff2", ".ttf", ".zip", ".gz",
                 ".bin", ".so", ".jar", ".keystore", ".db", ".sqlite", ".myc", ".npy", ".pyc", ".lock")
# The dot-folders a walk lists all the same (a repository's own tooling: its workflows and scripts); every other one,
# and every dotfile, is skipped. The rules of secrets hold inside them as anywhere.
ALLOWED_HIDDEN = {".github"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "data", "build", "dist", ".svelte-kit",
             "target", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
MAX_BYTES = 2_000_000
# Documents read (``pages.py``) at once, and between two writes of what was read.
READERS, DOCUMENTS_AT_ONCE = 2, 16
DOCUMENTS = "documents:"
# Files that hold secrets by their name or their kind: never listed, tracked or not.
SECRET_NAMES = {".env", ".envrc", ".netrc", ".npmrc", ".pypirc", ".git-credentials", ".pgpass", ".htpasswd", "id_rsa",
                "id_ed25519", "id_ecdsa", "id_dsa", "credentials.json", "secrets.yml", "secrets.yaml"}
SECRET_SUFFIXES = (".env", ".pem", ".key", ".p12", ".pfx", ".jks", ".der", ".kdbx", ".gpg", ".asc", ".tfstate",
                   ".tfstate.backup", ".tfvars")
# Folders every file of which is a secret: cloud and cluster credentials, SSH and GnuPG keys, a registry's logins.
SECRET_DIRS = {".aws", ".ssh", ".gnupg", ".kube", ".docker"}
# A private key written out: its opening line and then its first words (a line of its base64, or the header of an
# encrypted one), on the next line or after an escaped line end, or joined to it with a dash less, as a PDF's reader
# gives them -- never the opening line alone, which code that looks for keys holds too.
PRIVATE_KEY = re.compile(rb"-----BEGIN (?:[A-Z]{2,9} ){0,2}PRIVATE KEY-{4,5}(?:\\r)?(?:\\n|\r?\n){0,3}[ \t\"']{0,16}"
                         rb"(?:[A-Za-z0-9+/]{40}|Proc-Type:)")
# An access token written out: a cloud key's name, a code host's token; what a manual gives as an example is not one.
ACCESS_TOKEN = re.compile(rb"(?<![A-Za-z0-9_])(?:(?:AKIA|ASIA)[A-Z2-7]{16}|gh[pousr]_[A-Za-z0-9]{36,255}"
                          rb"|github_pat_[A-Za-z0-9]{22}_[A-Za-z0-9]{59})(?![A-Za-z0-9])")
# After a pass that removed files, the index is merged by at most this many pages (outside the pass): the removed
# words leave the store's bytes as the index merges, at a cost bounded whatever the store's size.
MERGE_PAGES = 4000
# A pass trusts a file's size and time to say it is unchanged only when the time is older than the pass before by
# this much: a file rewritten at the same size within the clock's tick -- or under a filesystem that keeps times to
# the second or two -- is read again (git's "racily clean" files).
RACY_NS = 2_000_000_000


class RootUnreadable(RuntimeError):
    """A source's root that cannot be listed (gone, unmounted, not readable): never read as an empty source."""


# A document of a source this indexer never held whole, and was not given: its text is not known here.
UNKNOWN = type("Unknown", (), {"__slots__": (), "__repr__": lambda self: "UNKNOWN"})()


def secret_name(rel):
    name = Path(rel).name.lower()
    return (name in SECRET_NAMES or name.startswith(".env.") or name.endswith(SECRET_SUFFIXES)
            or (name.endswith(".json") and name.replace("_", "-").startswith(("client-secret", "service-account")))
            or any(part.lower() in SECRET_DIRS for part in Path(rel).parts[:-1]))


def holds_private_key(data):
    """Whether a file's bytes hold a private key or an access token written out (``PRIVATE_KEY``, ``ACCESS_TOKEN``),
    whatever the file's name; a token of an example (one that says so, or a few characters repeated) is none."""
    return PRIVATE_KEY.search(data) is not None or any(
        not token.endswith(b"EXAMPLE") and len(set(token[-16:])) > 5
        for token in (found.group() for found in ACCESS_TOKEN.finditer(data)))


def why_left(rel):
    """Why a listing leaves ``rel`` out by its name (``kept``), in words."""
    if secret_name(rel):
        return "a secret's name"
    if any(part in SKIP_DIRS for part in Path(rel).parts[:-1]):
        return "in a folder of data or of built files"
    return "a kind the Mycelium does not read"


def kept(rel):
    """Whether a listing keeps ``rel``: no skipped kind of file, no secret, nothing under a skipped folder."""
    return (not rel.lower().endswith(SKIP_SUFFIXES) and not secret_name(rel)
            and not any(part in SKIP_DIRS for part in Path(rel).parts[:-1]))


def repository_top(root):
    """The top of the git repository that holds ``root`` (``root`` itself or a folder above it), or None."""
    here = Path(root).resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def listing(root):
    """The source's files, relative paths: what git tracks under it when it is (in) a repository that tracks
    something there (an index that cannot be read is refused by name, ``tracked.IndexUnreadable``), else a walk
    that skips dotfiles and dot-folders, ``ALLOWED_HIDDEN`` aside; never a ``data/``, never a file named for a
    secret. A root that cannot be
    listed is refused by name (``RootUnreadable``)."""
    return listing_and_blind(root)[0]


def looked_at(root):
    """Refused by name (``RootUnreadable``) when ``root`` is no folder that can be listed: gone, unmounted, closed."""
    if not Path(root).is_dir() or not os.access(root, os.R_OK | os.X_OK):
        raise RootUnreadable(f"{root} cannot be listed (gone, unmounted or not readable): its source is left as it "
                             f"is")


def listing_and_blind(root):
    """``listing``, and the folders a walk could not read (relative paths): a pass keeps what it held under them."""
    paths, blind = _walked(root)
    return [p for p in paths if kept(p)], blind


def passed_by(root, limit=20_000):
    """What a listing of ``root`` never names, for a person to be told of: (the folders it does not enter, by their
    relative path; how many files git does not track, 0 outside a repository). Read from the names alone, ``limit``
    entries at most."""
    root, folders, untracked, seen = Path(root), [], 0, 0
    top = repository_top(root)
    prefix = "" if top is None else root.resolve().relative_to(top).as_posix().rstrip(".")
    prefix = prefix + "/" if prefix else ""
    tracked = set() if top is None else {p[len(prefix):] for p in tracked_files(top) if p.startswith(prefix)}
    for base, dirs, names in os.walk(root):
        inner = [d for d in dirs if not d.startswith(".") or d in ALLOWED_HIDDEN]
        folders += [str((Path(base) / d).relative_to(root)) for d in sorted(inner) if d in SKIP_DIRS and d != "__pycache__"]
        dirs[:] = sorted(d for d in inner if d not in SKIP_DIRS)
        seen += len(names)
        if tracked:
            untracked += sum(1 for name in names if not name.startswith(".")
                             and str((Path(base) / name).relative_to(root)) not in tracked)
        if seen > limit:
            break
    return folders, untracked


def _walked(root):
    """Every file git tracks under ``root``, or a walk finds, and the folders the walk could not read."""
    root = Path(root)
    looked_at(root)
    blind = []
    top = repository_top(root)
    paths = None
    if top is not None:
        prefix = root.resolve().relative_to(top).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        paths = [p[len(prefix):] for p in tracked_files(top) if p.startswith(prefix)]
        if not paths and prefix:
            paths = None        # a folder the repository does not track: walked as any folder
    if paths is None:
        paths = []
        def unread(error):
            if getattr(error, "filename", None):
                if Path(error.filename) == root:
                    raise RootUnreadable(f"{root} cannot be listed ({error}): its source is left as it is")
                blind.append(str(Path(error.filename).relative_to(root)))

        for base, dirs, names in os.walk(root, onerror=unread):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and (not d.startswith(".") or d in ALLOWED_HIDDEN))
            for name in sorted(names):
                if not name.startswith("."):
                    paths.append(str((Path(base) / name).relative_to(root)))
    return paths, blind


def inside(root, full):
    """Whether ``full`` is a file of ``root`` itself: not a symbolic link, and resolving under ``root`` (a link
    may point anywhere, a directory of the path may have become one)."""
    try:
        return not full.is_symlink() and full.resolve().is_relative_to(Path(root).resolve())
    except OSError:
        return False


def file_lines(root, rel):
    """The lines of ``rel`` under ``root`` as the index read them (``\\r`` kept), or None: not inside the root (a
    link, or a path that resolves out of it), not a regular file (a FIFO is never opened for good), larger than
    MAX_BYTES (``largest``), not text, or holding a private key now (never shown, wherever its passages come from); a
    document's (a PDF, a Word file) are those its reader gives (``pages.text_of``)."""
    data = file_bytes(root, rel)
    if data is None:
        return None
    kind = pages.kind_of(rel)
    if kind is not None:
        try:
            data = pages.text_of(data, kind).encode("utf-8")
        except pages.Unread:
            return None
    return None if holds_private_key(data) else text_lines(data)


def held_lines(store, root, rel):
    """``file_lines``, a document's from the text the store keeps of those very bytes (``Store.extract``): None when it
    keeps none -- changed since the last pass, or refused --, for a search never waits for a reader."""
    kind = pages.kind_of(rel)
    if kind is None:
        return file_lines(root, rel)
    data = file_bytes(root, rel)
    text = None if data is None else store.extract(hashlib.sha256(data).hexdigest(), kind)
    return None if text is None else lines_of(text)


def kept_from_all(store, path):
    """Whether the file at ``path`` is kept from every index, not from this one alone: a private key is written in it
    (a document's, as its reader found it)."""
    folder, name = os.path.split(path)
    data = file_bytes(folder, name)
    if data is None:
        return False
    kind = pages.kind_of(name)
    if kind is not None:
        return store.extract_state(hashlib.sha256(data).hexdigest(), kind) == "keys"
    return holds_private_key(data)


def largest(rel):
    """The largest file read under this name, in bytes: a document's own bound, else MAX_BYTES."""
    return MAX_BYTES if pages.kind_of(rel) is None else pages.MAX_BYTES


def file_bytes(root, rel):
    """The bytes of ``rel`` under ``root``, read as a pass and a citation read them, or None: not inside the root,
    not a regular file, larger than MAX_BYTES; opened without following a link, so a file swapped for one after it
    was checked is not read through it."""
    full = Path(root) / rel
    if not inside(root, full):
        return None
    most = largest(rel)
    try:
        fd = os.open(full, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or held.st_size > most:
            return None
        # O_NOFOLLOW guards the last name alone: a folder above it swapped for a link is caught by where the open
        # file really is (Linux's /proc; elsewhere the check before the open stands alone).
        opened = f"/proc/self/fd/{fd}"
        if os.path.exists(opened) and not Path(os.path.realpath(opened)).is_relative_to(Path(root).resolve()):
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(most + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    return None if len(data) > most else data


# Bytes no text of cp1252 holds: what says that bytes that are not UTF-8 are no text at all.
CONTROLS = re.compile(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]")


def path_words(rel):
    return " ".join(rel.replace("/", " ").replace(".", " ").replace("_", " ").replace("-", " ").split())


def text_lines(data):
    """The lines of a file's bytes, or None when they are not text (``text_of``)."""
    text = text_of(data)
    return None if text is None else lines_of(text)


def text_of(data):
    """The text of a file's bytes, or None when they are not text: a null byte near its start, or neither UTF-8 (its
    byte order mark left out) nor the older Western encoding (cp1252) that documents were written in, with no control
    character."""
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if CONTROLS.search(data):
        return None
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError:
        return None


def _reader(store, name, held):
    """A source of documents read by id, as the store holds it now: the text this indexer was given (``held``:
    {doc_id: (text, sha256)}), while the store holds that document at the same sha; None when the store holds no such
    document -- never given, removed, or forgotten, by this indexer or another connection --; ``UNKNOWN`` when the
    store holds it otherwise than this indexer was given it (changed by another, or never given to this one)."""

    def read(doc_id):
        with store.lock:
            row = store.db.execute(
                "SELECT f.sha256 FROM file f JOIN source s ON s.id = f.source WHERE s.name = ? AND s.kind = "
                "'documents' AND f.path = ?", (name, doc_id)).fetchone()
        if row is None:
            return None
        kept = held.get(doc_id)
        return kept[0] if kept is not None and kept[1] == row[0] else UNKNOWN

    return read


class Indexer:
    def __init__(self, store, header="full"):
        self.store = store
        self.header = header
        self.last_stop = None   # why the last vector pass stopped (held, missing), said in the log too
        self.left_out = []      # (file, why) of the last pass over a folder: what it did not index, for its person
        self.readers = {}
        self._documents = {}    # name -> {doc_id: (text, sha256)}: the documents held, as given

    def forget(self, name):
        """The source ``name`` forgotten in the store (``Store.forget``, its counts returned), and what this indexer
        held of it dropped with it: a source of documents' texts, kept to check its citations -- an old citation is
        no longer read, by a searcher over ``readers`` too. Under the store's lock, as a pass."""
        with self.store.lock:
            counts = self.store.forget(name)
            self.readers.pop(name, None)
            self._documents.pop(name, None)
            return counts

    def index(self, name, root, kind="folder", sensitivity=None, paths=None):
        """A pass over a folder (its root kept absolute); ``sensitivity`` None keeps the source's own (private for a
        new one). One pass at a time on a store: its lock is held from the source's row to the commit."""
        root = Path(os.path.abspath(root))
        failed = self._read_documents(name, root, paths)
        with self.store.lock:
            self.store.begin()
            try:
                source = self.store.source(name, root, kind, sensitivity, commit=False)
                return self._index(source, root, paths, failed)
            except BaseException:
                # Nothing of a pass that fails stays: its drops and updates would otherwise be committed by the
                # next write on this connection, a file left with its new sha and no parts.
                self.store.db.rollback()
                raise

    def _read_documents(self, name, root, paths):
        """Before the pass and outside its lock: the text of each document of the source the store has none of, read
        (``pages.text_of``, READERS at once) and kept, a few at a time, so that a long reading holds no one off and a
        pass cut short loses no more than those. A document refused for good (``Store.extract_state``) is not read again;
        returns the paths of those that could not be read this time."""
        if paths is not None:
            looked_at(root)
        failed = set()
        row = self.store.db.execute("SELECT root FROM source WHERE name = ?", (name,)).fetchone()
        if row is not None and row[0] != str(root):
            return failed       # the source is another folder's: the pass says so, nothing of this one is read
        listed = [rel for rel in (listing(root) if paths is None else paths) if kept(rel) and pages.kind_of(rel)]
        store = self.store
        held = {row[0]: row[1:] for row in store.db.execute(
            "SELECT f.path, f.size, f.mtime_ns, f.sha256 FROM file f JOIN source s ON s.id = f.source "
            "WHERE s.name = ?", (name,))} if listed else {}

        def read(rel):
            kind, row = pages.kind_of(rel), held.get(rel)
            try:
                st = (root / rel).stat()
            except OSError:
                return None
            if row is not None and row[:2] == (st.st_size, st.st_mtime_ns):
                with store.lock:
                    if store.extract_state(row[2], kind) is not None:
                        return None
            data = file_bytes(root, rel)
            if data is None:
                return None
            sha = hashlib.sha256(data).hexdigest()
            with store.lock:
                if store.extract_state(sha, kind) is not None:
                    return None
            try:
                text = pages.text_of(data, kind)
            except pages.Unread as exc:
                logger.info("mycelium: a document is left out of the index: %s", exc)
                if exc.final:
                    return sha, kind, "", "unread"
                failed.add(rel)
                return None
            return sha, kind, text, ("no_words" if not text else
                                     "keys" if holds_private_key(text.encode("utf-8")) else "")

        with ThreadPoolExecutor(READERS, thread_name_prefix="mycelium-pages") as readers:
            for at in range(0, len(listed), DOCUMENTS_AT_ONCE):
                found = [one for one in readers.map(read, listed[at:at + DOCUMENTS_AT_ONCE]) if one is not None]
                if not found:
                    continue
                with store.lock:
                    store.begin()
                    try:
                        for one in found:
                            store.keep_extract(*one)
                        store.db.commit()
                    except BaseException:
                        store.db.rollback()
                        raise
        return failed

    def _index(self, source, root, paths, failed=()):
        started = time.perf_counter()
        began_ns = time.time_ns()
        store, db = self.store, self.store.db
        if paths is not None:
            looked_at(root)
            found, blind = list(paths), []
        else:
            found, blind = _walked(root)
        listed = [p for p in found if kept(p)]
        self.left_out = left_out = [(p, why_left(p)) for p in found if not kept(p)]
        last = store.meta(f"pass:{source}")
        trusted = int(last) - RACY_NS if last else None
        held = {r[0]: r[1:] for r in db.execute(
            "SELECT path, id, size, mtime_ns, sha256 FROM file WHERE source = ?", (source,))}
        generation = db.execute("SELECT generation FROM source WHERE id = ?", (source,)).fetchone()[0] + 1
        counts = {"added": 0, "changed": 0, "renamed": 0, "removed": 0, "unchanged": 0, "touched": 0,
                  "skipped": 0, "unreadable": 0, "parts": 0, "recut": 0, "left_out": len(found) - len(listed)}
        if held and not listed:
            raise RootUnreadable(f"{root} lists nothing where its source holds {len(held)} files (a drive unmounted, "
                                 f"its mount point left): refused; forget the source to empty it")
        recut = bool(held) and (store.meta(f"cutter:{source}") != str(CHUNKER_VERSION)
                                or store.meta(f"header:{source}") != self.header)
        def write(rel, st, sha, lines, old):
            if old is None:
                file_id = db.execute("INSERT INTO file(source, path, size, mtime_ns, sha256, lang, generation) "
                                     "VALUES (?, ?, ?, ?, ?, ?, ?)", (source, rel, st.st_size, st.st_mtime_ns, sha,
                                                                      language(rel), generation)).lastrowid
                counts["added"] += 1
            else:
                file_id = old[0]
                store.drop_parts(file_id)
                # Its card told of the old text: it goes with it, the pass owing the rewrite a change owes (264).
                db.execute("DELETE FROM card WHERE file = ?", (file_id,))
                db.execute("UPDATE file SET size = ?, mtime_ns = ?, sha256 = ?, generation = ? WHERE id = ?",
                           (st.st_size, st.st_mtime_ns, sha, generation, file_id))
                counts["changed"] += 1
            counts["parts"] += self._write_parts(file_id, rel, lines)

        # A file is written as it is read, its text not kept: only one that may be a held file under a new path (its
        # very bytes held) waits for the end of the walk, which says whether the old path is gone.
        shas = {row[3] for row in held.values()}
        reread = bool(held) and store.meta(f"pages:{source}") != str(pages.READER)     # documents, by another reader
        seen, fresh = set(), []
        unlooked = 0    # files that could not be looked at: kept as they were held
        for rel in listed:
            try:
                rel.encode("utf-8")
            except UnicodeEncodeError:
                counts["skipped"] += 1      # a name in bytes that are not UTF-8 cannot be kept or cited
                continue
            full = root / rel
            try:
                st = full.stat()
            except FileNotFoundError:
                continue                    # gone: removed below
            except OSError:
                seen.add(rel)               # it could not be looked at (a folder closed): what was held of it stays
                unlooked += 1
                continue
            if not inside(root, full) or not full.is_file() or st.st_size > largest(rel):
                counts["skipped"] += 1
                left_out.append((rel, "too large" if st.st_size > largest(rel) else "a link, or no plain file"))
                continue
            seen.add(rel)
            old, kind = held.get(rel), pages.kind_of(rel)
            again = recut or (reread and kind is not None)
            if (old and old[1] == st.st_size and old[2] == st.st_mtime_ns and not again and trusted is not None
                    and st.st_mtime_ns < trusted):
                counts["unchanged"] += 1
                continue
            data = file_bytes(root, rel)
            if data is None:
                counts["unreadable"] += 1   # gone from the index as a removed file is (a link put in its place too)
                left_out.append((rel, "could not be read"))
                seen.discard(rel)
                continue
            sha = hashlib.sha256(data).hexdigest()
            if kind is not None:
                why = store.extract_state(sha, kind)
                if why is None and (rel not in failed or (old and old[3] == sha)):
                    # Its text is not here though nothing refused it (another pass swept it, it changed meanwhile):
                    # what was held of it stays, the next pass reads it.
                    unlooked += 1
                    if old is None:
                        seen.discard(rel)
                    continue
                if why != "":
                    counts[why or "unread"] = counts.get(why or "unread", 0) + 1
                    left_out.append((rel, {"no_words": "no text in it (a scan)", "keys": "a key or a token written in it"}
                                     .get(why, "damaged, or locked by a password")))
                data = store.extract(sha, kind).encode("utf-8") if why == "" else None
                if data is not None and again and holds_private_key(data):
                    # Kept before the rule that refuses it: its text goes, as one read today would not come.
                    store.keep_extract(sha, kind, "", "keys")
                    store.meta("rewrite", owed_mark())
                    counts["keys"] = counts.get("keys", 0) + 1
                    left_out.append((rel, "a key or a token written in it"))
                    data = None
            elif holds_private_key(data):
                counts["keys"] = counts.get("keys", 0) + 1
                left_out.append((rel, "a key or a token written in it"))
                data = None
            lines = None if data is None else text_lines(data)
            if lines is None:
                if data is not None:
                    left_out.append((rel, "not text"))
                # Not text (any more), or a key written in it: what was indexed of it goes, as for a file removed.
                counts["skipped"] += 1
                seen.discard(rel)
                continue
            if old and old[3] == sha and again:
                store.drop_parts(old[0])
                db.execute("UPDATE file SET size = ?, mtime_ns = ?, generation = ? WHERE id = ?",
                           (st.st_size, st.st_mtime_ns, generation, old[0]))
                counts["parts"] += self._write_parts(old[0], rel, lines)
                counts["recut"] += 1
                continue
            if old and old[3] == sha:
                if old[1] == st.st_size and old[2] == st.st_mtime_ns:
                    counts["unchanged"] += 1    # read again for its recent time alone: nothing to write
                    continue
                db.execute("UPDATE file SET size = ?, mtime_ns = ? WHERE id = ?", (st.st_size, st.st_mtime_ns,
                                                                                   old[0]))
                counts["touched"] += 1
                continue
            if old is None and sha in shas:
                fresh.append((rel, st, sha, lines, old))
            else:
                write(rel, st, sha, lines, old)
        # A file under a folder the walk could not read is not gone: what was held of it stays.
        gone = {rel: row for rel, row in held.items() if rel not in seen
                and not any(rel.startswith(b.rstrip("/") + "/") for b in blind)}
        by_sha = {row[3]: rel for rel, row in gone.items()}
        for rel, st, sha, lines, old in fresh:
            moved = by_sha.pop(sha, None) if old is None else None
            if moved is not None:
                # The same file under a new path: its row (and id) kept, its parts cut again, since a module's
                # name and its tokens carry the path.
                file_id = gone.pop(moved)[0]
                store.drop_parts(file_id)
                db.execute("UPDATE file SET path = ?, size = ?, mtime_ns = ?, lang = ?, generation = ? WHERE id = ?",
                           (rel, st.st_size, st.st_mtime_ns, language(rel), generation, file_id))
                counts["parts"] += self._write_parts(file_id, rel, lines)
                counts["renamed"] += 1
                continue
            write(rel, st, sha, lines, old)
        for rel, row in gone.items():
            store.drop_parts(row[0])
            db.execute("DELETE FROM file WHERE id = ?", (row[0],))
            counts["removed"] += 1
        counts["vectors_dropped"] = store.orphan_vectors()
        store.orphan_extracts()
        moved = counts["added"] or counts["changed"] or counts["renamed"] or counts["removed"] or counts["recut"]
        secret = db.execute("SELECT sensitivity = 'secret' FROM source WHERE id = ?", (source,)).fetchone()[0]
        # The source's links, computed again whole from what its files now name (``links.py``), in this pass's
        # transaction, when it moved a file or they are due; one dropped by a pass that changed no file (a new
        # resolution, a recut) owes the rewrite a changed file owes: which file named which would stay in the pages'
        # free space. A secret source has none.
        found = None if secret else links.recompute(store, source, moved=bool(moved))
        if found is not None:
            counts["links"] = found["links"]
            if found["dropped"] and not (counts["changed"] or counts["renamed"] or counts["removed"]):
                store.meta("rewrite", owed_mark())
        db.execute("UPDATE source SET generation = ? WHERE id = ?", (generation, source))
        if not blind and not unlooked:
            # Only a pass that looked at every file says the source is cut by this cutter, and when it began.
            store.meta(f"cutter:{source}", CHUNKER_VERSION)
            store.meta(f"header:{source}", self.header)
            store.meta(f"pages:{source}", pages.READER)
            store.meta(f"pass:{source}", began_ns)
        counts["unreadable"] += unlooked
        counts["blind"] = len(blind)
        if counts["changed"] or counts["renamed"] or counts["removed"]:
            # Words were dropped: copies of their rows may stay in the pages' free space until the file is rewritten.
            # Owed in the pass's own transaction, so no end of the process loses it (``Store.rewrite``); a recut
            # drops no word the store does not hold again, and owes none.
            store.meta("rewrite", owed_mark())
        counts["seconds"] = round(time.perf_counter() - started, 2)
        store.episode("index", source, counts)
        db.commit()
        if counts["removed"]:
            self._merge()
        return counts

    def _merge(self):
        """After a pass that removed files, outside it: the index merged by at most MERGE_PAGES pages, so the removed
        words leave the store's bytes as it merges (``Store.purge(None)`` merges it whole). A merge that fails -- a
        full disk -- is said, and the pass it follows stands."""
        try:
            self.store.purge(MERGE_PAGES)
            self.store.db.commit()
        except Exception as exc:  # noqa: BLE001 - the pass is committed; its merge waits for the next one
            self.store.db.rollback()
            logger.warning("mycelium: the index was not merged after a removal, its removed words stay until it is "
                           "(%s)", exc)

    def index_documents(self, name, documents, sensitivity=None, complete=True):
        """A source that is not a folder: ``documents`` is ``{doc_id: text}``, the whole source when ``complete``
        (a document not given is removed), else only what changed; cut by its id's suffix (none: text). Its
        citations are checked through the texts it was given, kept as the source's reader until the next pass, each
        served only while the store holds it as given (``_reader``); a pass that is not complete adds to what it
        holds, keeping only what the store still holds as it was. A document whose id or text cannot be kept is
        skipped. The reader changes only once the pass is committed. A cutter of another version cuts every document
        again; only a complete pass marks the source cut by it. ``sensitivity`` None keeps the source's own."""
        with self.store.lock:
            self.store.begin()
            try:
                source = self.store.source(name, DOCUMENTS + name, "documents", sensitivity, commit=False)
                return self._index_documents(name, source, documents, complete)
            except BaseException:
                self.store.db.rollback()
                raise

    def _index_documents(self, name, source, documents, complete):
        started = time.perf_counter()
        store, db = self.store, self.store.db
        held = {r[0]: r[1:] for r in db.execute("SELECT path, id, sha256 FROM file WHERE source = ?", (source,))}
        generation = db.execute("SELECT generation FROM source WHERE id = ?", (source,)).fetchone()[0] + 1
        counts = {"added": 0, "changed": 0, "removed": 0, "unchanged": 0, "parts": 0, "recut": 0, "skipped": 0}
        recut = bool(held) and (store.meta(f"cutter:{source}") != str(CHUNKER_VERSION)
                                or store.meta(f"header:{source}") != self.header)
        given = {}
        for doc_id, text in dict(documents).items():
            try:
                if not isinstance(doc_id, str) or not isinstance(text, str):
                    raise TypeError("a document is a text under a name")
                doc_id.encode("utf-8")
                data = text.encode("utf-8")
            except (UnicodeEncodeError, TypeError):
                counts["skipped"] += 1      # an id or a text that cannot be kept or cited: the others are
                continue
            given[doc_id] = (text, hashlib.sha256(data).hexdigest())
        # What this indexer held that the store still holds as it was given: the rest was removed, forgotten or
        # changed by another connection meanwhile, and is no longer this indexer's to serve.
        before = {doc_id: kept for doc_id, kept in self._documents.get(name, {}).items()
                  if doc_id in held and held[doc_id][1] == kept[1]}
        mapping = dict(given) if complete else {**before, **given}
        for doc_id, (text, sha) in given.items():
            data = text.encode("utf-8")
            old = held.get(doc_id)
            if old and old[1] == sha and not recut:
                counts["unchanged"] += 1
                continue
            if old and old[1] == sha:
                store.drop_parts(old[0])
                db.execute("UPDATE file SET generation = ? WHERE id = ?", (generation, old[0]))
                counts["parts"] += self._write_parts(old[0], doc_id, lines_of(text))
                counts["recut"] += 1
                continue
            if old is None:
                file_id = db.execute("INSERT INTO file(source, path, size, mtime_ns, sha256, lang, generation) "
                                     "VALUES (?, ?, ?, 0, ?, ?, ?)", (source, doc_id, len(data), sha,
                                                                     language(doc_id), generation)).lastrowid
                counts["added"] += 1
            else:
                file_id = old[0]
                store.drop_parts(file_id)
                db.execute("UPDATE file SET size = ?, sha256 = ?, generation = ? WHERE id = ?",
                           (len(data), sha, generation, file_id))
                counts["changed"] += 1
            counts["parts"] += self._write_parts(file_id, doc_id, lines_of(text))
        if complete:
            for doc_id, row in held.items():
                if doc_id not in given:
                    store.drop_parts(row[0])
                    db.execute("DELETE FROM file WHERE id = ?", (row[0],))
                    counts["removed"] += 1
        counts["vectors_dropped"] = store.orphan_vectors()
        db.execute("UPDATE source SET generation = ? WHERE id = ?", (generation, source))
        if complete or not held:
            # A complete pass cut every document by this cutter; so did a first one, whatever it was given.
            store.meta(f"cutter:{source}", CHUNKER_VERSION)
            store.meta(f"header:{source}", self.header)
        if counts["changed"] or counts["removed"]:
            store.meta("rewrite", owed_mark())  # words dropped: as a folder's pass does
        counts["seconds"] = round(time.perf_counter() - started, 2)
        store.episode("index", source, counts)
        db.commit()
        self._documents[name] = mapping
        self.readers[name] = _reader(self.store, name, mapping)
        if counts["removed"]:
            self._merge()
        return counts

    def status(self, name, root, paths=None):
        """What a pass over ``root`` would do, read from the files' sizes and times alone (nothing hashed, nothing
        written), and how long it would take, from the passes before: {new, touched, gone, estimate_seconds}."""
        db = self.store.db
        row = db.execute("SELECT id FROM source WHERE name = ?", (name,)).fetchone()
        held = {} if row is None else {r[0]: (r[1], r[2]) for r in db.execute(
            "SELECT path, size, mtime_ns FROM file WHERE source = ?", (row[0],))}
        listed = paths if paths is not None else listing(Path(root))
        new = touched = 0
        seen = set()
        for rel in listed:
            try:
                st = (Path(root) / rel).stat()
            except OSError:
                continue
            seen.add(rel)
            if rel not in held:
                new += 1
            elif held[rel] != (st.st_size, st.st_mtime_ns):
                touched += 1
        rate = None
        for episode in self.store.episodes(None if row is None else row[0], 10):
            d = episode["detail"]
            work = d.get("added", 0) + d.get("changed", 0) + d.get("renamed", 0) + d.get("recut", 0)
            if work and d.get("seconds") is not None:
                rate = d["seconds"] / work
                break
        return {"new": new, "touched": touched, "gone": len(set(held) - seen),
                "estimate_seconds": None if rate is None else round(rate * (new + touched), 1)}

    def _write_parts(self, file_id, rel, lines):
        db = self.store.db
        doc = module_doc(rel, lines)
        db.execute("UPDATE file SET module_doc = ? WHERE id = ?", (doc, file_id))
        words_of_path = path_words(rel)
        n = 0
        try:
            parts = cut(rel, lines)
        except Exception as exc:  # noqa: BLE001 - one file's syntax never ends the pass of all the others
            logger.warning("mycelium: %s could not be cut by its syntax (%s): cut by its lines", rel, type(exc).__name__)
            parts = cut(rel, lines, plain=True)
        for part in parts:
            # The digest is of the lines cited, whole; the words and the vector, of the run of them the part is.
            sha = hashlib.sha256("\n".join(lines[part.first - 1:part.last]).encode("utf-8")).hexdigest()
            body = body_of(part.kind, lines, part.first, part.last)
            embed_sha = text_sha(embedded_text(self.header, rel, part.kind, part.symbol, doc, body))
            part_id = db.execute("INSERT INTO part(file, kind, symbol, first, last, sha256, embed_sha) "
                                 "VALUES (?, ?, ?, ?, ?, ?, ?)", (file_id, part.kind, part.symbol, part.first,
                                                                  part.last, sha, embed_sha)).lastrowid
            db.execute("INSERT INTO fts(rowid, path, body, words, said) VALUES (?, ?, ?, ?, ?)",
                       (part_id, words_of_path, body, subwords(body + " " + part.symbol), "\n".join(part.said)))
            db.executemany("INSERT INTO symbol(part, name, qualname, kind) VALUES (?, ?, ?, ?)",
                           [(part_id, *d) for d in part.defines])
            db.executemany("INSERT INTO ref(part, name, kind, module) VALUES (?, ?, ?, ?)",
                           [(part_id, *r) for r in part.refs])
            n += 1
        return n

    def _part_texts(self, key):
        """(embed_sha, text) for each embedded text that has no vector under ``key``, read again from its source
        (only those files are read); a text whose lines changed since its pass is left out (the next index pass
        cuts its file again)."""
        db = self.store.db
        rows = db.execute(
            "SELECT p.embed_sha, f.path, p.kind, p.symbol, p.first, p.last, f.module_doc, s.root, s.kind "
            "FROM part p JOIN file f ON f.id = p.file JOIN source s ON s.id = f.source WHERE p.embed_sha != '' "
            "AND p.embed_sha NOT IN (SELECT embed_sha FROM vector WHERE encoder = ?) ORDER BY f.id, p.first",
            (key,)).fetchall()
        lines_of = {}
        for embed_sha, rel, kind, symbol, first, last, doc, root, source_kind in rows:
            if (root, rel) not in lines_of:
                lines_of = {(root, rel): self._source_lines(root, source_kind, rel)}
            lines = lines_of[(root, rel)]
            if lines is None:
                continue
            text = embedded_text(self.header, rel, kind, symbol, doc, body_of(kind, lines, first, last))
            if text_sha(text) == embed_sha:
                yield embed_sha, text

    def _source_lines(self, root, source_kind, rel):
        """A part's file read again as a citation reads it (``file_lines``), a document through the reader this
        indexer holds; None when it cannot be (a document this indexer does not know included)."""
        if source_kind == "documents":
            reader = self.readers.get(root[len(DOCUMENTS):])
            text = reader(rel) if reader is not None else None
            return None if text is None or text is UNKNOWN else lines_of(text)
        return held_lines(self.store, root, rel)

    def embed(self, embedder, batch=32, processor_texts=0, tell=None):
        """Vectors for every embedded text that has none under ``embedder``'s encoder (see the module's doc). A pass
        of at most ``processor_texts`` texts may place the encoder on the processor, and sends its texts one by one:
        a question asked meanwhile waits behind one text at most; a larger pass waits for the card. ``tell`` is called
        with (texts done, texts to do) after each batch."""
        started = time.perf_counter()
        store, db = self.store, self.store.db
        key = embedder.encoder.key
        with store.lock:
            wanted = {}
            for embed_sha, text in self._part_texts(key):
                wanted.setdefault(embed_sha, text)
        todo = sorted(wanted.items(), key=lambda item: (len(item[1]), item[0]))
        embedder.processor = 0 < len(todo) <= processor_texts and vector_seams._processor_on()
        if embedder.processor:
            batch = 1
        # An episode holds numbers: why a pass stopped is said in the log and kept here, never written.
        counts = {"embedded": 0, "refused": 0, "held": False, "missing": False}
        refused = set()     # the texts the engine refused in this pass
        self.last_stop = None
        for at in range(0, len(todo), batch):
            chunk = todo[at:at + batch]
            try:
                vectors, _refused = embedder.texts([text for _sha, text in chunk])
            except Held as exc:
                self._stopped(counts, key, exc)
                break
            except EncoderMissing as exc:
                counts["missing"], self.last_stop = True, str(exc)
                logger.warning("mycelium: the vector pass under %s stopped: %s", key, exc)
                break
            try:
                with self._writing():
                    batch_embedded, batch_refused = 0, set()
                    for (embed_sha, _text), vector in zip(chunk, vectors):
                        if vector is None:
                            batch_refused.add(embed_sha)
                            continue
                        # A text that left the store while the engine answered (an index pass meanwhile) is not
                        # kept.
                        batch_embedded += db.execute(
                            "INSERT OR REPLACE INTO vector(embed_sha, encoder, dim, data) SELECT ?, ?, ?, ? "
                            "WHERE EXISTS (SELECT 1 FROM part WHERE embed_sha = ?)",
                            (embed_sha, key, len(vector), to_blob(vector), embed_sha)).rowcount
                    store.vectors_changed()
            except StoreBusy as exc:
                # Another connection writes the store: the batch is not kept, the pass stops as a held one does.
                self._stopped(counts, key, exc)
                break
            if tell is not None:
                tell(at + len(chunk), len(todo))
            counts["embedded"] += batch_embedded
            counts["refused"] += len(batch_refused)
            refused |= batch_refused
        try:
            with self._writing():
                # While another encoder is read, this one replaces it only once it covers every part: its vectors
                # go at the change. On a store with no encoder read, the texts the engine refused in this very pass
                # and still lacking are set aside, if it covers anything. A part this indexer could not read again
                # (another header, a reader it does not hold, a file changed since) is never set aside.
                lacking = self._lacking(key)
                counts["uncovered"] = len(lacking - refused)
                active = store.active_encoder()
                if not counts["held"] and not counts["missing"] and (active is None or active["key"] != key):
                    ready = not lacking if active is not None else not counts["uncovered"] and self._covers(key)
                    if ready:
                        store.activate(key, embedder.encoder.card())
                        counts["activated"] = True
                counts["seconds"] = round(time.perf_counter() - started, 2)
                store.episode("embed", None, counts)
        except StoreBusy as exc:
            counts.pop("uncovered", None)
            counts.pop("activated", None)
            self._stopped(counts, key, exc)
        return counts

    def _stopped(self, counts, key, exc):
        """A vector pass held -- by the governor, a busy engine, or another connection writing the store --: what it
        wrote is kept, the next pass takes up the rest."""
        counts["held"], self.last_stop = True, str(exc)
        logger.info("mycelium: the vector pass under %s is held: %s", key, exc)

    @contextmanager
    def _writing(self):
        """The store's lock and its write lock (``Store.begin``) held while one batch of writes is made and committed,
        rolled back if it fails."""
        with self.store.lock:
            self.store.begin()
            try:
                yield
                self.store.db.commit()
            except BaseException:
                self.store.db.rollback()
                raise

    def _lacking(self, key):
        """The embedded texts with no vector under ``key`` ('' for parts with no embedded text yet)."""
        return {r[0] for r in self.store.db.execute(
            "SELECT DISTINCT embed_sha FROM part WHERE embed_sha = '' OR embed_sha NOT IN "
            "(SELECT embed_sha FROM vector WHERE encoder = ?)", (key,))}

    def _covers(self, key):
        """Whether any part has a vector under ``key``."""
        return self.store.db.execute(
            "SELECT EXISTS (SELECT 1 FROM part p JOIN vector v ON v.embed_sha = p.embed_sha AND v.encoder = ?)",
            (key,)).fetchone()[0] == 1

    def vector_status(self, encoder):
        """What the vectors are, written nothing: the encoder read, the parts and those with a vector under
        ``encoder``, and what the last vector pass said (held, missing)."""
        db = self.store.db
        texts = db.execute("SELECT COUNT(DISTINCT embed_sha) FROM part WHERE embed_sha != ''").fetchone()[0]
        covered = db.execute("SELECT COUNT(DISTINCT p.embed_sha) FROM part p JOIN vector v ON v.embed_sha = "
                             "p.embed_sha AND v.encoder = ?", (encoder.key,)).fetchone()[0]
        last = next((e["detail"] for e in self.store.episodes(None, 50) if e["action"] == "embed"), None)
        active = self.store.active_encoder()
        return {"active": None if active is None else active["key"], "encoder": encoder.key, "texts": texts,
                "with_vector": covered, "held": bool(last and last.get("held")),
                "missing": bool(last and last.get("missing")), "why": self.last_stop}
