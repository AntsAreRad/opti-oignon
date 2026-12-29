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
governor as background work. Vectors that wait are said, taken up again every ``RESUME_S`` seconds while this process
lives, and by the next pass otherwise. What a pass did not index is named with why; a store found damaged is made
again by the pass that was asked for."""
import hashlib
import logging
import os
import re
import threading

from . import place, projects, tool
from .store import StoreError

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

PREFIX = "code_"
SOURCE = "folder"
_lock = threading.Lock()
RESUME_S, RESUME_TRIES = 300.0, 288     # a waiting vector pass, taken up again: every 5 minutes, for a day
MAX_NAMED = 5                           # files left out, named after a pass
MADE_HERE = re.compile(rf"{PREFIX}[a-z0-9-]+_[0-9a-f]{{16}}\Z")
WAITS = "its search by meaning waits, its search by words works"
_resuming = set()                       # the corpora whose waiting vectors have a timer
_now = {}       # the corpora a pass is at work on, or was last: corpus -> what is said of it


def corpus_of(root):
    """The corpus of the folder ``root``, by its real path."""
    real = os.path.realpath(root)
    name = re.sub(r"[^a-z0-9]+", "-", os.path.basename(real).lower()).strip("-")[:40]
    return f"{PREFIX}{name or 'folder'}_{hashlib.sha256(os.fsencode(real)).hexdigest()[:16]}"


def made_here(corpus):
    """Whether a corpus's name is one the platform makes, for a copied folder or a project: never the owner's own."""
    return MADE_HERE.match(corpus) is not None or projects.project_of(corpus) is not None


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
            if not made_here(corpus):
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
        return {"corpus": held, "state": "failed", "said": f"its store cannot be read ({type(exc).__name__})"
                + ("" if owners else ": ask for the index again to have it made anew")}
    if store is None:
        failed = now.get("state") == "failed"
        return {"corpus": held, "state": "failed" if failed else "none", "said": now.get("said", "") if failed else ""}
    real = os.path.realpath(root)
    with store.lock:
        sources = [one for one in store.sources() if os.path.realpath(one["root"]) == real]
        files = sum(store.db.execute("SELECT COUNT(*) FROM file WHERE source = ?", (one["id"],)).fetchone()[0] for one in sources)
        last = next((seen["at"] for one in sources for seen in store.episodes(one["id"], 1)), "")
        said = "" if owners else now["said"] if "said" in now else _unfinished(store)
    if owners and not any(one["sensitivity"] in tool.ALLOW for one in sources):
        said = "kept secret: no run searches it"
    return {"corpus": held, "state": "yours" if owners else "ready", "files": files, "at": last, "said": said}


def _unfinished(store):
    """What a pass of an earlier run of the application left waiting, read from the store itself; "" when nothing."""
    from . import vectors as encoder
    from .index import Indexer

    try:
        settings = encoder.load_settings()
        if not settings.enabled:
            return ""
        held = Indexer(store, header=settings.header).vector_status(settings.encoder)
    except Exception as exc:  # noqa: BLE001 - the words are searched all the same
        logger.info("mycelium: what a folder's index still waits for could not be read (%s)", type(exc).__name__)
        return ""
    if held["active"] == held["encoder"] or held["with_vector"] >= held["texts"]:
        return ""
    return f"{WAITS} ({held['with_vector']} of {held['texts']} texts read): ask for the index again to go on"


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
    if _taken_up(said["said"]):
        resume_later(corpus)


def _taken_up(said):
    """Whether what a pass said is that its vectors wait for an engine or a pass that ends."""
    return WAITS in said and "not installed" not in said


def resume_later(corpus, tries=RESUME_TRIES):
    """The folder's waiting vector pass run again in ``RESUME_S`` seconds, on a thread of its own, while it waits; one
    timer at a time for a folder, none beside a pass; while it runs it is a pass as any other (``start``, ``forget``)."""
    with _lock:
        if tries <= 0 or corpus in _resuming:
            return False
        _resuming.add(corpus)

    def again():
        with _lock:
            _resuming.discard(corpus)
            if _now.get(corpus, {}).get("state") != "ready":
                return          # a pass is at work, failed, or the index is gone: nothing to take up
            kept = [one for one in _now[corpus]["said"].split("; ") if WAITS not in one]
            _now[corpus] = {"state": "working", "said": "its words can be searched; now their meaning"}
        left = _resumed(corpus)
        with _lock:
            _now[corpus] = {"state": "ready", "said": "; ".join(kept + left)}
        if _taken_up("; ".join(left)):
            resume_later(corpus, tries - 1)

    timer = threading.Timer(RESUME_S, again)
    timer.daemon = True
    timer.start()
    return True


def _resumed(corpus):
    """The vector pass alone over an existing store; what it left undone, in words."""
    from . import vectors as encoder
    from .index import Indexer

    try:
        settings = encoder.load_settings()
        if not settings.enabled:
            return []
        store = place.open_to_write(corpus, make=False)
    except place.NoStore:
        return []
    except Exception as exc:  # noqa: BLE001 - said by its kind, and tried again
        return [f"{WAITS} ({type(exc).__name__})"]
    try:
        return _vectors(Indexer(store, header=settings.header), settings, encoder,
                        lambda done, todo: _told(corpus, done, todo))
    finally:
        store.close()


def index(corpus, root, files, vectors=True):
    """The pass itself; what it left undone, in words, empty when nothing."""
    from . import vectors as encoder
    from .index import Indexer, file_bytes, kept, why_left
    from .route import _indexable

    folder = os.path.realpath(_indexable(root))
    left_out = [(path, why_left(path)) for path in files if not kept(path)]
    paths = []
    for path, digest in files.items():
        if not kept(path):
            continue
        if _digest(file_bytes(folder, path)) == digest:
            paths.append(path)
        else:
            left_out.append((path, "changed or gone since it was copied, or too large"))
    if not paths:
        # Nothing of it may stay: what the store holds is of a copy this one is not.
        if corpus in place.corpora():
            place.remove_store(corpus)
        raise StoreError("no file of this copy is of a kind the Mycelium reads, or all were changed since")
    settings = encoder.load_settings()
    store, remade = place.open_sound(corpus)
    left = [] if remade is None else ["the index could not be opened: put aside, and made again" if remade.aside
                                      else "the index was damaged: made again"]
    try:
        indexer = Indexer(store, header=settings.header)
        indexer.index(SOURCE, folder, paths=paths)
        left_out += indexer.left_out
        if left_out:
            more = len(left_out) - MAX_NAMED
            left.append(f"{len(left_out)} of its {len(files)} file(s) left out: "
                        + ", ".join(f"{path} ({why})" for path, why in left_out[:MAX_NAMED])
                        + (f" and {more} more" if more > 0 else ""))
        if store.meta("rewrite") and not store.rewrite():
            left.append("the words of its removed files stay in its pages until the next pass")
        if vectors and settings.enabled:
            with _lock:
                if corpus in _now:
                    _now[corpus]["said"] = "its words can be searched; now their meaning"
            left += _vectors(indexer, settings, encoder, lambda done, todo: _told(corpus, done, todo))
    finally:
        store.close()
    return "; ".join(left)


def _told(corpus, done, todo):
    """How far a vector pass is, for who asks meanwhile."""
    with _lock:
        if _now.get(corpus, {}).get("state") == "working":
            _now[corpus]["said"] = f"its words can be searched; now their meaning ({done} of {todo} texts)"


def _digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def _vectors(indexer, settings, encoder, tell=None):
    waits = WAITS
    try:
        with place.one_vector_pass():
            counts = indexer.embed(encoder.Embedder(settings.encoder, settings.timeout_s), settings.batch,
                                   settings.processor_texts, tell)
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
