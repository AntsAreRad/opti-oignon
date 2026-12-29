"""The Mycelium as the agent's tool: ``mycelium_search(query, k?)``, and the card the agent's prompt carries.

The sources a run searches are those rooted where the run's workspace was cloned from (``workspace_root``: the host
folder ``sandbox_workspace`` recorded for the session, its real path), public or private, in the store that holds
them: never another source of that store -- a folder elsewhere the owner indexed beside it --, never another store,
never a secret source. A run with no workspace, a workspace not cloned from a host folder, or a folder no store holds,
is told so, with the owner's route that indexes a folder; a store the platform's opener refuses is named as such,
never as a folder not indexed. A store is read read-only (``place.open_to_read``); it is kept open for the process
while its file is the one opened and the machine's security mode the one it was opened under, opened again otherwise
(so the platform's opener judges it again -- a plaintext store is refused in Bulbe), and closed as soon as its file is
gone -- always under its lock, never under a running search. One search at a time reads a store (its lock): its
connection is one. One folder indexed under two sources of a store gives each passage once.

A search asks the judge (``rerank``) when its settings can be read, and the bridge for a French question; each that
cannot be had leaves the search to the others, said in one line. Each passage is widened as the frozen recipe widened
them (myc5x, D8): 20 lines at least, around the part found, and the passages of one file that meet or overlap merged,
until none do, and held to the lines the file has now; it is cited ``path:first-last`` with the state of its lines
(``fresh``, ``modified``, ``gone``) and given while the answer has room -- at most ``MAX_BYTES`` bytes and ``MAX_LINES``
lines in all, under the agent loop's caps on an observation (16384 bytes, 256 lines), a line longer than
``MAX_LINE_CHARS`` cut and said -- but a paragraph written on one line, given whole up to ``MAX_PROSE_CHARS`` and past
it by the runs of it the search found --: a passage that does not fit is given its first lines that do, its citation saying
which, a passage of which no line fits is named and the next ones still tried, and the passages past the bound are
named by their citations. When the judge said that no passage
answers, the answer says that verdict first, and that the judge is wrong about one time in four or five on a question
the corpus does answer. What the tool gives back is data: the agent's loop wraps every tool result as untrusted
before the model reads it. A handler never raises. The lines its answers gave are kept by the run's handler
(``handler.shown``) once the agent loop says the model was given them, after its caps (``handler.delivered``): the
citation gate (``gate``) checks the run's final answer against them."""
import json
import logging
import os
import threading

from . import gate, pages, passage, place
from . import map as mycelium_map
from .chunk import is_prose, language, run_of
from .store import written_now

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

TOOL = "mycelium_search"
MAP_TOOL = "mycelium_map"
MAX_MAP_PATH = 1000     # a path asked of the map, at most
MAX_OPENED = 25         # files the agent says it opened, for the walk, at most
ALLOW = ("public", "private")
DEFAULT_K = 5
MAX_K = 10
MORE_LINES = 8          # lines a document's passage is moved out by, at each end, to hold its sentences whole
MIN_LINES = 20          # a passage of 20 lines at least (myc5x, D8)
MAX_BYTES = 14000       # the whole answer, under the agent loop's 16384 bytes of an observation (obs_max_bytes)
MAX_LINES = 200         # the whole answer, under the agent loop's 256 lines of an observation (obs_max_lines)
MAX_LINE_CHARS = 400    # a longer line (minified code, a data line) is cut and said
MAX_PROSE_CHARS = 4000  # a line of prose is a paragraph: given whole up to there, past it the runs of it that were found
MAX_NAMED = 20          # citations named past the bound, at most
# Silences the answer keeps from the model, logged by their key alone: why the value head or the deep search stood
# aside says nothing of the passages (a stage that was itself silent says so under its own name).
QUIET = ("value", "deep")
MAX_QUERY = 2000        # of a longer question, its two ends
ROUTE = "python -m opti_oignon mycelium index CORPUS FOLDER"
NO_WORKSPACE = ("No workspace is bound to this run, so no Mycelium corpus is searched. The owner indexes a folder with "
                f"`{ROUTE}`, and a run whose workspace was cloned from that folder searches it.")
UPLOADED = ("This run's workspace was not cloned from a host folder, so no Mycelium corpus belongs to it. A run whose "
            f"workspace is cloned from a folder the owner indexed with `{ROUTE}` searches it.")
NO_CORPUS = ("No Mycelium corpus is indexed for this run's workspace (cloned from {root}). The owner indexes it with "
             f"`{ROUTE}`, or with /index in `oo code`.")
ANOTHER_COPY = ("The index of this run's folder is of another copy of it, which holds other files or other versions of them: "
                "it is not searched until /index in `oo code` has brought it to this one.")
DAMAGED = "The index of this run's folder cannot be read: nothing is searched. /index in `oo code` makes it again."
UNREADABLE = ("No readable Mycelium corpus holds this run's workspace (cloned from {root}); the store of {names} could "
              "not be opened ({why}) and may hold it: indexing again does not help, the store is refused as it is.")
BEING_WRITTEN = ("The index of this run's folder is being updated: nothing is searched this time. Ask again in a "
                 "moment.")
JUDGED_NONE = ("The judge read the first passages and found that none of them answers this question. The judge is "
               "wrong about one time in four or five on questions the corpus does answer: the closest passages "
               "follow.")

_open = {}              # store path -> (device, inode, security mode, Store)
MAX_MATRICES = 2        # stores whose vectors stay in memory between a chat's questions, at most
_matrices = {}          # store path -> ((device, inode, security mode), its own mark, the matrices its searchers read), last used last
_lock = threading.Lock()


def asked_of(query):
    """What is searched of a question: all of it, or its first and last words when a long text is pasted in it."""
    half = MAX_QUERY // 2
    return query if len(query) <= MAX_QUERY else f"{query[:half]}\n{query[-half + 1:]}"


def _workspace(sandbox):
    """('none', None), ('uploaded', None) or ('cloned', the real path of the host folder it was cloned from)."""
    if sandbox is None:
        return "none", None
    try:
        session_id = sandbox.session_id
        path = sandbox.sandbox_manager.get_workspace_path(session_id)
        if not session_id or not path:
            return "none", None
        from opti_oignon import sandbox_workspace

        root = sandbox_workspace.get_workspace_manifests().get_cloned_root(session_id, path)
    except Exception:  # noqa: BLE001 - a run with no readable workspace searches nothing
        return "none", None
    return ("cloned", os.path.realpath(root)) if root else ("uploaded", None)


def _of_this_copy(sandbox, root, corpus, store):
    """Whether the run may read this store: one made for a folder's copies, only while it holds nothing this copy does
    not (``folders.serves``). Asked under the store's lock."""
    from opti_oignon import sandbox_workspace

    from . import folders

    if corpus != folders.corpus_of(root):
        return True
    session = sandbox.session_id
    path, kept = sandbox.sandbox_manager.get_workspace_path(session), sandbox_workspace.get_workspace_manifests()
    return folders.serves(corpus, root, store, folders.files_of(kept.get_manifest(session, path) or {},
                                                                kept.get_cloned_mount(session, path)))


def workspace_root(sandbox):
    """The real path of the host folder the run's workspace was cloned from, or None."""
    return _workspace(sandbox)[1]


def _mode():
    try:
        from opti_oignon import provenance

        return provenance.machine_mode()
    except Exception:  # noqa: BLE001 - a mode that cannot be read is the tighter one
        return "bulbe"


def _close(store):
    try:
        store.close()
    except Exception:  # noqa: BLE001 - a connection to a removed file closes as it can
        pass


def _close_after(store):
    """Close ``store`` once no search holds it (its lock)."""
    with store.lock:
        _close(store)


def forget_matrices(path):
    """The matrices held of the store at ``path`` let go: its file is being removed."""
    with _lock:
        _matrices.pop(str(path), None)


def matrices_of(store):
    """The matrices of a store opened for one question, kept from a question to the next (``Store.matrices``, each read
    again when the store's generation moves): those of the MAX_MATRICES stores asked last, while their file is the one
    read and the security mode the one it was read under. The store itself is opened, and judged, at each question."""
    path, mode = store.path, _mode()
    with _lock:
        for other in [p for p, (seen, _born, _held) in _matrices.items() if _file_now(p, mode) != seen]:
            del _matrices[other]
        now = _file_now(path, mode)
        if now is None:
            return {}
        # A disk may give a new file the number of the one removed: the store itself says which it is.
        born = store.mark()
        _seen, other, held = _matrices.pop(path, (now, born, {}))
        held = held if other == born else {}
        _matrices[path] = (now, born, held)
        while len(_matrices) > MAX_MATRICES:
            del _matrices[next(iter(_matrices))]
        return held


def _file_now(path, mode):
    """(device, inode, ``mode``) of the store's file, or None when it is gone."""
    try:
        now = os.stat(path)
    except OSError:
        return None
    return now.st_dev, now.st_ino, mode


def _evict_gone():
    """Every store kept open whose file is gone or replaced: forgotten, then closed once no search holds it."""
    stale = []
    with _lock:
        for path, held in list(_open.items()):
            try:
                now = os.stat(path)
                gone = held[:2] != (now.st_dev, now.st_ino)
            except OSError:
                gone = True
            if gone:
                stale.append(_open.pop(path)[3])
    for store in stale:
        _close_after(store)


def _store(corpus):
    """The corpus's store, read-only, kept while its file is the one opened under the same security mode; None when
    it is gone."""
    path = str(place.path_for(corpus))
    mode = _mode()
    try:
        held_file = os.stat(path)
    except OSError:
        held_file = None
    stale = None
    try:
        with _lock:
            held = _open.get(path)
            if held is not None and held_file is not None and \
                    held[:3] == (held_file.st_dev, held_file.st_ino, mode):
                return held[3]
            if held is not None:
                stale = _open.pop(path)[3]
            if held_file is None:
                return None
            store = place.open_to_read(corpus)
            _open[path] = (held_file.st_dev, held_file.st_ino, mode, store)
            return store
    finally:
        if stale is not None:
            _close_after(stale)


def corpus_for(root, refused=None):
    """(corpus, store, the names of its public or private sources rooted at ``root``, compared by real path), or
    None. A store that cannot be read is passed over, said in the log and named in ``refused`` (corpus -> why)."""
    _evict_gone()
    if not root:
        return None
    from .folders import corpus_of, made_here

    for corpus in place.corpora():
        try:
            store = _store(corpus)
        except Exception as exc:  # noqa: BLE001 - one unreadable store hides no other
            logger.warning("mycelium: the store of %s cannot be read for the agent's tool (%s)", corpus,
                           type(exc).__name__)
            if refused is not None and (corpus == corpus_of(root) or not made_here(corpus)):
                refused[corpus] = str(exc)[:200] or type(exc).__name__
            continue
        if store is None:
            continue
        with store.lock:
            sources = store.sources()
        names = tuple(s["name"] for s in sources
                      if s["sensitivity"] in ALLOW and os.path.realpath(s["root"]) == root)
        if names:
            return corpus, store, names
    return None


def _said_path(path):
    """A host path as the tool says it: quoted, its control characters escaped."""
    return json.dumps(str(path))


def _not_found(root, refused):
    """Why no corpus answers for ``root``: none holds it, or the stores that may were refused."""
    from .folders import corpus_of

    if any(written_now(why) for why in refused.values()):
        return BEING_WRITTEN
    if root and corpus_of(root) in refused:
        return DAMAGED
    if refused:
        names = ", ".join(sorted(refused))
        why = "; ".join(f"{name}: {refused[name]}" for name in sorted(refused))
        return UNREADABLE.format(root=_said_path(root), names=names, why=why)
    return NO_CORPUS.format(root=_said_path(root))


def cited():
    """How the agent is told to cite."""
    return gate.CITE.format(where='[path:first-last] or [path:line]: "complete source sentence" [path:first-last]')


def card(sandbox):
    """The lines the agent's tools section carries about what this run searches, or why nothing."""
    state, root = _workspace(sandbox)
    if state == "none":
        return "Mycelium: " + NO_WORKSPACE
    if state == "uploaded":
        return "Mycelium: " + UPLOADED
    refused = {}
    found = corpus_for(root, refused)
    if found is None:
        return "Mycelium: " + _not_found(root, refused)
    corpus, store, names = found
    with store.lock:
        if not _of_this_copy(sandbox, root, corpus, store):
            return "Mycelium: " + ANOTHER_COPY
        lines = []
        for source in store.sources():
            if source["name"] not in names:
                continue
            files = store.db.execute("SELECT COUNT(*) FROM file WHERE source = ?", (source["id"],)).fetchone()[0]
            last = next(iter(store.episodes(source["id"], 1)), None)
            lines.append(f"  - {source['name']} ({source['kind']}, {files} files"
                         + (f", indexed {last['at']})" if last else ")"))
    return ("Mycelium: mycelium_search searches what the owner indexed of this run's workspace, in the corpus `"
            + corpus + "`, by symbols, full text and meaning; its passages are cited [path:first-last]. "
            + cited() + " Your final answer's citations are checked against the lines this search gave you, by rules (each "
            "quoted sentence whole and word for word, each citation's lines; not whether your reasoning is right), "
            "and the verdict is shown with it. A passage marked modified or gone no longer says what the file says now. "
            "mycelium_map walks the same corpus's map without reading any file: a folder's sub-folders and files, a "
            "file's parts (with their lines), what it defines, the settings it reads, its tests, docs and users -- "
            "to find where to search, not something to cite. "
            "Its sources:\n" + "\n".join(lines))


def _settings_or_none(load, make):
    try:
        return make(load())
    except Exception as exc:  # noqa: BLE001 - a stage whose settings cannot be read is silent
        logger.info("mycelium: a stage of the agent's tool is off (%s)", exc)
        return None


def _deep():
    """The agent's deep search (``mycelium.yaml`` ``deep``, on as shipped): None when ``deep.agent`` is off or its
    settings cannot be read (logged). It has no answer model until a run's handler gives it its own (``for_turn``)."""
    from .deep import Deep
    from .deep import load_settings as deep_settings

    settings = _settings_or_none(deep_settings, lambda read: read)
    return Deep(settings) if settings is not None and settings.agent else None


def _searcher(store, names):
    from .bridge import Bridge
    from .bridge import load_settings as bridge_settings
    from .rerank import Reranker
    from .rerank import load_settings as rerank_settings
    from .search import Searcher
    from .value import shipped_head

    return Searcher(store, allow=ALLOW, bridge=_settings_or_none(bridge_settings, Bridge),
                    reranker=_settings_or_none(rerank_settings, Reranker), sources=names, head=shipped_head(),
                    deep=_deep())


def _count(value):
    if value is None:
        return DEFAULT_K
    if type(value) is not int:
        raise ValueError("k is a whole number of passages")
    return max(1, min(MAX_K, value))


def _to_sentences(lines, path, first, last):
    """``first``..``last`` moved out, MORE_LINES at most on each side, to hold whole the sentences a document's
    passage starts and ends in: what a model is to quote whole, it must have been given whole."""
    if not path.lower().endswith(passage.DOCUMENTS):
        return first, last
    above = max(0, first - 1 - MORE_LINES)
    near = passage.paged("\n".join(lines[above:last + MORE_LINES]))
    low = sum(len(line) + 1 for line in lines[above:first - 1])
    high = low + sum(len(line) + 1 for line in lines[first - 1:last]) - 1
    held = [(a, b) for a, b in passage.sentences(near) if a < high and b > low] if high - low <= MAX_BYTES else []
    if not held:
        return first, last
    return (min(first, above + near.count("\n", 0, held[0][0]) + 1),
            max(last, above + near.count("\n", 0, held[-1][1]) + 1))


def widened(searcher, hits):
    """The passages, each widened to MIN_LINES lines at least around its part and held to the lines the file has now,
    those of one file -- one folder's file, whatever source of the store names it -- that meet or overlap merged until
    none do, in the order their first part came; each with the state of its lines read now."""
    spans, lines_of = [], {}
    for hit in hits:
        root = searcher.held_root(hit)
        key = (os.path.realpath(root) if root and not root.startswith("documents:") else root, hit["path"])
        if key not in lines_of:
            lines_of[key] = searcher.source_lines(root, hit["path"]) if root else None
        lines = lines_of[key]
        total = len(lines) if lines is not None else hit["last"]
        first, last = hit["first"], hit["last"]
        missing = MIN_LINES - (last - first + 1)
        if missing > 0:
            first = max(1, first - missing // 2)
            last = min(total, first + MIN_LINES - 1)
            first = max(1, min(first, last - MIN_LINES + 1))
        last = min(last, max(total, 1))
        first = min(first, last)
        if lines and first <= total:
            first, last = _to_sentences(lines, hit["path"], first, last)
        spans.append({"key": key, "path": hit["path"], "first": first, "last": last, "parts": [hit], "lines": lines})
    merged = True
    while merged:
        merged = False
        for i, span in enumerate(spans):
            for other in spans[i + 1:]:
                if other["key"] == span["key"] and other["first"] <= span["last"] + 1 \
                        and other["last"] >= span["first"] - 1:
                    span["first"], span["last"] = min(span["first"], other["first"]), max(span["last"], other["last"])
                    span["parts"].extend(other["parts"])
                    spans.remove(other)
                    merged = True
                    break
            if merged:
                break
    for span in spans:
        state = "fresh"
        if span["lines"] is None:
            state = searcher.verify(span["parts"][0])
            state = "gone" if state == "fresh" else state
        elif any(searcher.verify(part) != "fresh" for part in span["parts"]):
            state = "modified"
        span["state"] = state
    return spans


def _size(text):
    return len(text.encode("utf-8"))


def _shown(line, runs=(), code=False):
    """A line as the answer gives it: a line longer than MAX_LINE_CHARS cut, its cut said; a paragraph on one line whole
    up to MAX_PROSE_CHARS, past it the ``runs`` of it that were found, what stands between them counted. In a file of
    ``code`` a long line is no paragraph, whatever its strings hold, unless a run of it was found."""
    prose = is_prose(line) and (bool(runs) or not code)
    if len(line) <= (MAX_PROSE_CHARS if prose else MAX_LINE_CHARS):
        return line
    if prose:
        out, at = [], 0
        for start, end in sorted(set(runs)) or [(0, MAX_PROSE_CHARS)]:
            if start > at:
                out.append(f"[... {start - at} characters of this line left out] ")
            out.append(line[max(start, at):end])
            at = max(at, end)
        return "".join(out) + (f" [... {len(line) - at} more characters of this line]" if at < len(line) else "")
    return line[:MAX_LINE_CHARS] + f" [... {len(line) - MAX_LINE_CHARS} more characters of this line]"


def render(searcher, found, judged, shown=None):
    """The tool's answer: the judge's verdict when it found none, the silences (``QUIET``'s logged, not shown), then
    the widened passages while the answer has room (MAX_BYTES, MAX_LINES in all, every head and the closing line
    counted): a passage that does not fit gives its first lines that do, a passage of which no line fits is named and
    the next ones tried, and once a passage is cut the others are named. The lines given are offered to ``shown``
    (``gate.Shown``), as they were read, for the citation gate: they count once the agent loop says the model was given
    them (``Shown.delivered``)."""
    out = []
    if judged is False:
        out.append(JUDGED_NONE)
    quiet = sorted(set(found.silent) & set(QUIET))
    if quiet:
        logger.info("mycelium: stages left out of the agent's search: %s", ", ".join(quiet))
    shown_silent = {k: v for k, v in found.silent.items() if k not in QUIET}
    if shown_silent:
        said = "; ".join(f"{k}: {v}" for k, v in sorted(shown_silent.items()))
        out.append("Stages left out of this search: " + said[:1000])
    if not found.hits:
        out.append("No passage of the corpus matches this search.")
        return "\n".join(out)
    # The closing line names at most MAX_NAMED citations: its room is kept from the start.
    closing_room = 200 + MAX_NAMED * 120
    used_bytes = sum(_size(block) + 2 for block in out) + closing_room
    used_lines = sum(block.count("\n") + 2 for block in out) + 2
    named, cut, records = [], False, []
    for span in widened(searcher, found.hits):
        cite = f"{span['path']}:{span['first']}-{span['last']}"
        page = pages.page_said(span["path"], span["lines"], span["first"], span["last"])
        page = page and page + "; "
        if cut:
            named.append(cite)
            continue
        runs = {}
        for part in span["parts"]:
            run = run_of(part["kind"])
            if run is not None:
                runs.setdefault(part["first"], []).append(run)
        body = [] if span["lines"] is None else span["lines"][span["first"] - 1:span["last"]]
        head_room = _size(cite) + 160
        given, size = [], head_room
        code = language(span["path"]) not in ("text", "markdown")
        for n, line in enumerate(body, span["first"]):
            # Of a long line, the runs found, the best first: as many as the room holds, one at least.
            found_runs = runs.get(n, [])
            line = _shown(body[n - span["first"]], found_runs, code)
            while len(found_runs) > 1 and used_bytes + size + _size(line) + 1 > MAX_BYTES:
                found_runs = found_runs[:-1]
                line = _shown(body[n - span["first"]], found_runs, code)
            if used_bytes + size + _size(line) + 1 > MAX_BYTES or used_lines + len(given) + 3 > MAX_LINES:
                break
            given.append(line)
            size += _size(line) + 1
        if body and not given:
            named.append(cite)          # not a line of it fits: named, and the next passage tried
            continue
        if len(given) < len(body):
            last = span["first"] + len(given) - 1
            head = (f"[{span['path']}:{span['first']}-{last}] ({page}{span['state']}; lines {last + 1}-{span['last']} of "
                    "this passage left out: the answer's bound)")
            cut = True
        else:
            head = f"[{cite}] ({page}{span['state']})"
        block = head + ("\n" + "\n".join(given) if given else "")
        if given:
            # The lines as they were read, not as cut for the answer: the gate reads the file the same way. Each with
            # the offset in its block just past it as given: the gate keeps the lines the model was given whole.
            ends, end = [], len(head)
            for line in given:
                end += 1 + len(line)
                ends.append(end)
            records.append((len(out), span["key"][0], span["path"], span["first"],
                            span["lines"][span["first"] - 1:span["first"] - 1 + len(given)], ends))
        out.append(block)
        used_bytes += _size(block) + 2
        used_lines += len(given) + 2
    if named:
        more = len(named) - MAX_NAMED
        out.append("Passages left out by the answer's bound: " + ", ".join(named[:MAX_NAMED])
                   + (f", and {more} more" if more > 0 else ""))
    answer = "\n\n".join(out)
    if shown is not None and records:
        starts = [0]
        for block in out:
            starts.append(starts[-1] + len(block) + 2)
        shown.offer(answer, [(root, path, first, lines, [starts[at] + end for end in ends])
                             for at, root, path, first, lines, ends in records])
    return answer


def make_handler(sandbox, answer_model=None):
    """The run's handler of ``mycelium_search``: what the owner indexed of the run's workspace, searched (see the
    module's doc); never raises. ``answer_model``, the model the run's loop is driven by: the answer model of its
    conversation, the one the deep search may ask (None: it asks none). ``handler.shown`` keeps the lines its answers
    gave the model (``gate.Shown``): the run's citation gate reads them; ``handler.delivered(answer, given)`` is how
    the agent loop says what of an answer the model was given, once its caps are applied."""
    state, root = _workspace(sandbox)
    shown = gate.Shown()

    def handle(arguments):
        try:
            arguments = arguments if isinstance(arguments, dict) else {}
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return "mycelium_search needs a query: what to look for, in words or identifiers."
            query = asked_of(query)
            try:
                k = _count(arguments.get("k"))
            except ValueError as exc:
                return f"mycelium_search: {exc}."
            if state == "none":
                return NO_WORKSPACE
            if state == "uploaded":
                return UPLOADED
            refused = {}
            held = corpus_for(root, refused)
            if held is None:
                return _not_found(root, refused)
            corpus, store, names = held
            with store.lock:        # one search at a time on the store's one connection
                if not _of_this_copy(sandbox, root, corpus, store):
                    return ANOTHER_COPY
                searcher = _searcher(store, names)
                if getattr(searcher, "deep", None) is not None:     # this call's own: the run's model, for it alone
                    searcher.deep = searcher.deep.for_turn(answer_model)
                found = searcher.find(query, k, rerank=searcher.reranker is not None)
                judged = searcher.reranker.found(found.hits) if searcher.reranker is not None else None
                # Again: another copy's pass may have ended meanwhile.
                if not _of_this_copy(sandbox, root, corpus, store):
                    return ANOTHER_COPY
                return render(searcher, found, judged, shown)
        except Exception as exc:  # noqa: BLE001 - a tool's failure is said to the model, never raised into the run
            if written_now(exc):
                return BEING_WRITTEN
            logger.warning("mycelium: the agent's search failed (%s)", type(exc).__name__)
            return f"The Mycelium could not search this time ({type(exc).__name__})."

    handle.shown = shown
    handle.delivered = shown.delivered
    return handle


def _bounded(text):
    """``text`` held to an answer's bounds (``MAX_BYTES``, ``MAX_LINES``, a line longer than ``MAX_LINE_CHARS`` cut),
    what is cut said."""
    lines = text.splitlines()
    out, size = [], 0
    for at, line in enumerate(lines):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " [line cut]"
        if len(out) >= MAX_LINES - 1 or size + _size(line) > MAX_BYTES - 100:
            out.append(f"... {len(lines) - at} more lines not shown")
            break
        out.append(line)
        size += _size(line)
    return "\n".join(out)


def make_map_handler(sandbox):
    """The run's handler of ``mycelium_map``: the map of one source of the corpus that holds the run's workspace
    (``map.branch``) -- a folder's sub-folders and files, a file's parts and links --, drawn from the store alone: the
    same corpus, the same public or private sources, the same store and lock as the search; held to the same bounds.
    ``path`` is a folder or a file relative to the source's root (empty: the root); ``source`` names one of the run's
    sources, needed only when it has several; ``opened``, the files the agent has opened (at most ``MAX_OPENED``), asks
    instead for the files to open next from them (``map.walk``: linked, and by the same names). Never raises."""
    state, root = _workspace(sandbox)

    def handle(arguments):
        try:
            arguments = arguments if isinstance(arguments, dict) else {}
            path = arguments.get("path") or ""
            source = arguments.get("source")
            opened = arguments.get("opened") or []
            if (not isinstance(opened, list) or len(opened) > MAX_OPENED
                    or not all(isinstance(p, str) and len(p) <= MAX_MAP_PATH for p in opened)):
                return (f"mycelium_map: opened is a list of at most {MAX_OPENED} paths of the corpus, relative to its "
                        f"root, each at most {MAX_MAP_PATH} characters.")
            if opened and path:
                return "mycelium_map: give a path or opened, not both: a path's map, or the files to open next."
            if not isinstance(path, str) or len(path) > MAX_MAP_PATH:
                return ("mycelium_map: path is a folder or a file of the corpus, relative to its root, at most "
                        f"{MAX_MAP_PATH} characters (empty: the root).")
            if source is not None and not isinstance(source, str):
                return "mycelium_map: source is the name of one of this run's sources, as the Mycelium line says it."
            if state == "none":
                return NO_WORKSPACE
            if state == "uploaded":
                return UPLOADED
            refused = {}
            held = corpus_for(root, refused)
            if held is None:
                return _not_found(root, refused)
            corpus, store, names = held
            if not source:
                if len(names) > 1:
                    return "mycelium_map needs a source: this run's are " + ", ".join(names) + "."
                source = names[0]
            if source not in names:
                return (f"mycelium_map: no source named {json.dumps(source)} among this run's ("
                        + ", ".join(names) + ").")
            with store.lock:        # the store's one connection, one reader at a time
                if not _of_this_copy(sandbox, root, corpus, store):
                    return ANOTHER_COPY
                if opened:
                    return _bounded(mycelium_map.walk(store, source, opened))
                return _bounded(mycelium_map.branch(store, source, path))
        except Exception as exc:  # noqa: BLE001 - a tool's failure is said to the model, never raised into the run
            logger.warning("mycelium: the agent's map walk failed (%s)", type(exc).__name__)
            return f"The Mycelium could not walk its map this time ({type(exc).__name__})."

    return handle
