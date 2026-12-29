"""What the page draws of a corpus: its files in the order they came, and the links between them.

The drawing is the index itself. A file is a knot, its folder a cord, a link of the store (``links.py``) a thread
between two knots; nothing is drawn that the store does not hold. Files are given in the order of their rows, which is
the order they arrived in, so a page that grows them one by one shows how the corpus grew. The store keeps no day of
arrival, and none is said; a file's last change is its own date.

A corpus of more than ``LIMIT`` files is given by its folders, as deep as ``LIMIT`` knots allow: a folder is then one
knot, which says how many files it holds and opens (``under``). A folder that holds more than ``LIMIT`` files itself
gives the ones with the most passages, and says how many it leaves out.

A secret source is never read here, at each query, as in the search. Reads the store only; writes nothing."""
from collections import defaultdict

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

LIMIT = 400             # the knots of one drawing
NEAR = 5                # the closest files said of one
MAX_SAID = 220          # characters of a file's first sentence
_SEEN = "source.sensitivity IN ('public', 'private')"


def _files(store, under):
    """The rows of the files under the folder ``under``, in the order they came: id, source, path, its change, its
    passages, its last line and its first sentence."""
    prefix = under.strip("/") + "/" if under.strip("/") else ""
    return store.db.execute(
        "SELECT file.id, source.name, file.path, file.mtime_ns, COUNT(part.id), COALESCE(MAX(part.last), 0), "
        "CASE WHEN file.module_doc != '' THEN file.module_doc ELSE COALESCE((SELECT head.symbol FROM part head "
        "WHERE head.file = file.id AND head.kind = 'section' ORDER BY head.first LIMIT 1), '') END "
        "FROM file JOIN source ON source.id = file.source LEFT JOIN part ON part.file = file.id "
        f"WHERE {_SEEN} AND substr(file.path, 1, ?) = ? GROUP BY file.id ORDER BY file.id",
        (len(prefix), prefix)).fetchall(), len(prefix)


def _links(store):
    if store.db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'link'").fetchone() is None:
        return []       # a store of schema 3, read as it is
    return store.db.execute(
        "SELECT link.src, link.dst, link.evidence FROM link JOIN file ON file.id = link.src "
        f"JOIN source ON source.id = file.source WHERE {_SEEN}").fetchall()


def _folder_at(path, start, depth):
    """The folder that stands for ``path``, ``depth`` folders below the one looked at; the path itself above it."""
    steps = path[start:].split("/")
    return path[:start] + "/".join(steps[:depth]) if len(steps) > depth else path


def _depth(rows, start, limit):
    """How many folders deep the drawing goes: None when every file has its knot, else the deepest that fits."""
    if len(rows) <= limit:
        return None
    best, deepest = 1, max(row[2][start:].count("/") for row in rows)
    for depth in range(1, deepest + 1):
        if len({(row[1], _folder_at(row[2], start, depth)) for row in rows}) > limit:
            break
        best = depth
    return best


def growth(store, under="", limit=LIMIT):
    """``{knots, links, files, passages, left}`` of the store under a folder: each knot ``{id, source, path, passages,
    ...}`` in the order it came -- a file with its ``lines``, ``changed`` (seconds) and ``said``, a folder with its
    ``files`` --, the links ``[from, to, places]`` by the knots' places in the list, the files and passages under the
    folder, and how many knots were left out."""
    with store.lock:
        rows, start = _files(store, under)
        links = _links(store)
    depth, knots, place_of = _depth(rows, start, limit), {}, {}
    for file_id, source, path, changed, passages, lines, said in rows:
        shown = path if depth is None else _folder_at(path, start, depth)
        place_of[file_id] = key = (source, shown)
        if shown == path:
            knots[key] = {"id": file_id, "source": source, "path": path, "passages": passages, "lines": lines,
                          "changed": changed // 1_000_000_000, "said": " ".join(said.split())[:MAX_SAID]}
            continue
        held = knots.setdefault(key, {"id": file_id, "source": source, "path": shown, "passages": 0, "files": 0})
        held["passages"] += passages
        held["files"] += 1
    kept = sorted(knots, key=lambda key: (-knots[key]["passages"], knots[key]["id"]))[:limit]
    order = {key: at for at, key in enumerate(sorted(kept, key=lambda key: knots[key]["id"]))}
    between = defaultdict(int)
    for one, other, places in links:
        a, b = order.get(place_of.get(one)), order.get(place_of.get(other))
        if a is not None and b is not None and a != b:
            between[a, b] += places
    return {"knots": [knots[key] for key in order], "links": [[a, b, n] for (a, b), n in sorted(between.items())],
            "files": len(rows), "passages": sum(row[4] for row in rows), "left": len(knots) - len(order)}


def near(store, file_id, limit=NEAR):
    """The files whose words are the closest to those of a file, the closest first: ``[{id, path}]``. A file is the mean
    of its passages' vectors under the encoder in use; one with none is close to nothing, and none is invented for it.
    How close is not said: a figure of one encoder means nothing to a reader."""
    import numpy as np

    with store.lock:
        encoder = store.active_encoder()
        if encoder is None:
            return []
        rows = store.db.execute(
            "SELECT file.id, file.path, vector.dim, vector.data FROM part JOIN file ON file.id = part.file "
            "JOIN source ON source.id = file.source JOIN vector ON vector.embed_sha = part.embed_sha "
            f"AND vector.encoder = ? WHERE {_SEEN}", (encoder["key"],))
        sums, paths = {}, {}
        for one, path, dim, data in rows:
            read = np.frombuffer(data, dtype=np.float16).astype(np.float32)
            if len(read) != dim:
                continue        # a damaged row speaks for no file
            paths[one] = path
            sums[one] = sums[one] + read if one in sums else read
    if file_id not in sums:
        return []
    asked = sums[file_id] / max(float(np.linalg.norm(sums[file_id])), 1e-9)
    close = {one: float(total @ asked) / max(float(np.linalg.norm(total)), 1e-9)
             for one, total in sums.items() if one != file_id and total.shape == asked.shape}
    return [{"id": one, "path": paths[one]} for one in sorted(close, key=lambda one: (-close[one], one))[:limit]]


def counts(store):
    """``{files, passages, links}`` of the store, a secret source left out."""
    with store.lock:
        files, passages = store.db.execute(
            "SELECT COUNT(DISTINCT file.id), COUNT(part.id) FROM file JOIN source ON source.id = file.source "
            f"LEFT JOIN part ON part.file = file.id WHERE {_SEEN}").fetchone()
        return {"files": files, "passages": passages, "links": len(_links(store))}
