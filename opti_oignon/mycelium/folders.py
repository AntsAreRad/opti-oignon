"""The folder of a workspace in the Mycelium, indexed when its person asks for it (``oo code``'s ``/index``).

One store per folder, ``code_``, its name and a digest of its real path; one source, ``folder``, private, rooted there,
which is how a run over a copy of that folder finds it (``tool.corpus_for``). A pass reads the files the copy was made
of and no other, and only while they are what was copied, to the byte -- what was left out of the copy never enters the
store, and what it held of a file no longer copied leaves it --, by the indexer's own rules (no secret's name, no
private key, no link). The store is one for all the copies of the folder: a run searches it only while all it holds is
in the run's own copy (``serves``), so that what one copy left out is not read through another's index. A folder the
owner indexed by the route keeps that index, whatever its sensitivity: nothing is made beside it, and nothing of it is
changed or removed here; nor is anything made while a store that may be such a one cannot be read.

A pass runs on a thread of its own, one at a time for a folder: the words first, which need no model, then the
vectors as the owner's route runs them -- one pass at a time on the install, each request admitted by the resource
governor as background work. Vectors held are said, and the next pass takes them up."""
import hashlib
import logging
import os
import re
import threading

from . import place, tool
from .store import StoreError

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

PREFIX = "code_"
SOURCE = "folder"
_lock = threading.Lock()
_now = {}       # the corpora a pass is at work on, or was last: corpus -> what is said of it


def corpus_of(root):
    """The corpus of the folder ``root``, by its real path."""
    real = os.path.realpath(root)
    name = re.sub(r"[^a-z0-9]+", "-", os.path.basename(real).lower()).strip("-")[:40]
    return f"{PREFIX}{name or 'folder'}_{hashlib.sha256(os.fsencode(real)).hexdigest()[:16]}"


def files_of(manifest, mount):
    """The copied files, path in their folder to digest: ``manifest`` names them from the workspace, under ``mount``."""
    under = f"{mount.strip('/')}/" if mount and mount.strip("/.") else ""
    return {path[len(under):]: digest for path, digest in sorted(manifest.items()) if path.startswith(under)}


def serves(corpus, root, store, files):
    """Whether a run over a copy made of ``files`` may read this store: always one of the owner's own; one made here,
    only while each file it holds is one of these, to the byte. Asked under the store's lock."""
    if corpus != corpus_of(root):
        return True
    return all(files.get(path) == digest for path, digest in store.db.execute("SELECT path, sha256 FROM file"))


def _owners(root):
    """(the owner's own corpus rooted there, whatever its sensitivity, or None; the stores that could not be read)."""
    real, unread = os.path.realpath(root), []
    for corpus in place.corpora():
        if corpus == corpus_of(root):
            continue
        try:
            store = tool._store(corpus)
            if store is None:
                continue
            with store.lock:
                roots = [one["root"] for one in store.sources()]
        except Exception as exc:  # noqa: BLE001 - it may be the one: named, never passed over
            logger.warning("mycelium: the store of %s cannot be read (%s)", corpus, type(exc).__name__)
            unread.append(corpus)
            continue
        if any(os.path.realpath(one) == real for one in roots):
            return corpus, unread
    return None, unread


def state(root):
    """What is said of the folder's index: ``state`` is none, working, ready, failed or yours (the owner's own, made
    by the route); with its corpus, its files, when it was last read, and what waits or went wrong."""
    corpus = corpus_of(root)
    with _lock:
        now = dict(_now.get(corpus, {}))
    if now.get("state") == "working":
        return {"corpus": corpus, **now}
    owners, _unread = _owners(root)
    held = owners or corpus
    try:
        store = tool._store(held)
    except Exception as exc:  # noqa: BLE001 - said by its kind
        return {"corpus": held, "state": "failed", "said": f"its store cannot be read ({type(exc).__name__})"}
    if store is None:
        failed = now.get("state") == "failed"
        return {"corpus": held, "state": "failed" if failed else "none", "said": now.get("said", "") if failed else ""}
    real = os.path.realpath(root)
    with store.lock:
        sources = [one for one in store.sources() if os.path.realpath(one["root"]) == real]
        files = sum(store.db.execute("SELECT COUNT(*) FROM file WHERE source = ?", (one["id"],)).fetchone()[0] for one in sources)
        last = next((seen["at"] for one in sources for seen in store.episodes(one["id"], 1)), "")
    said = "" if owners else now.get("said", "")
    if owners and not any(one["sensitivity"] in tool.ALLOW for one in sources):
        said = "kept secret: no run searches it"
    return {"corpus": held, "state": "yours" if owners else "ready", "files": files, "at": last, "said": said}


def start(root, files, vectors=True):
    """A pass over ``files`` (path to digest) of the folder ``root``, on a thread of its own; what is said of it now."""
    corpus = corpus_of(root)
    owners, unread = _owners(root)
    if owners:
        return state(root)
    if unread:
        return {"corpus": corpus, "state": "failed", "said": f"the store of {', '.join(unread)} cannot be read, and may be your own index "
                                                             "of this folder: nothing is made beside it"}
    with _lock:
        if _now.get(corpus, {}).get("state") == "working":
            return {"corpus": corpus, **_now[corpus]}
        _now[corpus] = {"state": "working", "said": "reading its files"}
    try:
        threading.Thread(target=_pass, args=(corpus, root, dict(files), vectors), daemon=True, name="folder-index").start()
    except RuntimeError:
        with _lock:
            _now[corpus] = {"state": "failed", "said": "the pass could not be started: ask again"}
        return state(root)
    return {"corpus": corpus, "state": "working", "said": "reading its files"}


def _pass(corpus, root, files, vectors):
    try:
        said = {"state": "ready", "said": index(corpus, root, files, vectors)}
    except StoreError as exc:
        said = {"state": "failed", "said": str(exc)}
    except Exception as exc:  # noqa: BLE001 - nothing of a failed pass stays (its rollback): said by its kind
        logger.warning("mycelium: the pass over a workspace's folder failed (%s)", type(exc).__name__)
        said = {"state": "failed", "said": f"the pass failed, nothing of it kept ({type(exc).__name__})"}
    with _lock:
        _now[corpus] = said


def index(corpus, root, files, vectors=True):
    """The pass itself; what it left undone, in words, empty when nothing."""
    from . import vectors as encoder
    from .index import Indexer, file_bytes, kept
    from .route import _indexable

    folder = os.path.realpath(_indexable(root))
    paths = [path for path, digest in files.items() if kept(path) and _digest(file_bytes(folder, path)) == digest]
    if not paths:
        # Nothing of it may stay: what the store holds is of a copy this one is not.
        if corpus in place.corpora():
            place.remove_store(corpus)
        raise StoreError("no file of this copy is of a kind the Mycelium reads, or all were changed since")
    settings = encoder.load_settings()
    store = place.open_to_write(corpus)
    left = []
    try:
        indexer = Indexer(store, header=settings.header)
        counts = indexer.index(SOURCE, folder, paths=paths)
        if counts.get("unreadable"):
            left.append(f"{counts['unreadable']} file(s) could not be read")
        if store.meta("rewrite") and not store.rewrite():
            left.append("the words of its removed files stay in its pages until the next pass")
        if vectors and settings.enabled:
            with _lock:
                if corpus in _now:
                    _now[corpus]["said"] = "its words can be searched; now their meaning"
            left += _vectors(indexer, settings, encoder)
    finally:
        store.close()
    return "; ".join(left)


def _digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def _vectors(indexer, settings, encoder):
    waits = "its search by meaning waits for the next pass, its search by words works"
    try:
        with place.one_vector_pass():
            counts = indexer.embed(encoder.Embedder(settings.encoder, settings.timeout_s), settings.batch, settings.processor_texts)
    except place.AnotherVectorPass:
        return [f"{waits} (another one is under way)"]
    except Exception as exc:  # noqa: BLE001 - the words are kept; the next pass takes up the rest
        return [f"{waits} ({type(exc).__name__})"]
    if counts["missing"]:
        return [f"{waits} (the encoder is not installed)"]
    return [f"{waits} (the engine is busy)"] if counts["held"] else []


def forget(root):
    """The folder's own store overwritten and removed; whether there was one. The owner's own index is never touched,
    and a pass at work is waited for by asking again (``StoreError``)."""
    corpus = corpus_of(root)
    with _lock:
        if _now.get(corpus, {}).get("state") == "working":
            raise StoreError("a pass over this folder is at work: ask again at its end")
        there = corpus in place.corpora()
        if there:
            place.remove_store(corpus)
        _now.pop(corpus, None)
    return there
