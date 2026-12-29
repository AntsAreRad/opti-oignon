"""Finding in the Mycelium: a question -> cited spans, each with why it is there.

Three lists, fused by their reciprocal ranks (K = 60): the identifiers of the question looked up in the symbol
table (exact, free); the full-text index (FTS5, bm25 over the path, the text, the words inside its identifiers and
what the code says to a person -- raised, logged, printed), a part of the tests keeping a share of its bm25 only (a
test's name is a sentence that holds the words of any question); and the vectors of the active encoder (exact
cosine over the matrix, held while the store's generation holds). With a bridge, the first two are asked a French
question's words in English and as typed, together (a French document holds the words typed alone), and -- when its settings say ``rewrite`` (off as shipped) -- the full text is
asked a second time with the words the question's code would use (a fourth list, ``rewritten``); without one,
``lexical_query`` is what the first two are asked; the vectors are asked the question as it was typed. With a value
head (``value.Shipped``, the one ``mycelium.yaml`` turns on), the files of the fused list's first parts are ordered by
it (``traits.rows_of`` of this search's own lists, asked once; ``value.order``) and the first ``POOL`` passages are
sorted by their file's place in that order, the others left as they came; it is applied only to the three lists it
was learned under, the store's active encoder the card it names, whole, and each source's texts embedded under its
header -- otherwise, or when the vectors or the traits are silent, the passages keep their fused order and
``silent["value"]`` says why. With a deep search (``deep.Deep``) and the head's order, the answer model chooses among
the first files of that order (``deep.SHOWN``), each shown with the signatures of its three parts closest to the
question by the vectors' cosine; the passages are then those parts of the files it chose, in its order, then the
head's, none twice -- and the judge is not asked; without the head, it is not asked (``silent["deep"]``). A search
may ask the reranker to judge its first passages, read from that order as deep
as the reranker judges, then cut to k. A stage that cannot answer -- no encoder active,
the engine missing, the governor holding the question, the bridge's or the reranker's model away -- is silent, and
the search says why with its passages (``find``: ``Found(hits, silent)``, the silences its own; ``search`` gives the
passages and keeps the last silences on the searcher): the search answers by the others. Every stage reads only the
sources of the sensitivities ``allow`` names -- and, with ``sources``, only the sources named. The vectors' matrix is
the store's, one per set of sensitivities and of sources read, shared by every searcher of the store and read again
when its generation moves. Every result names its part, its lines and the
sha256 of its text: ``Searcher.verify`` says whether the source still says that, a citation read through the store
(``Searcher.lines``) -- never through the root or the path it carries, which a model may have written."""
import hashlib
import itertools
import os
import threading
from collections import namedtuple
from pathlib import Path

from . import pages
from .chunk import body_of, lines_of
from .lexis import identifiers, match_expression, question_terms
from .vectors import Embedder, Encoder, VectorError, from_blobs

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

K = 60
DEPTH = 100
# The passages a value head sorts by its order of their files: as many as it was measured on.
POOL = 20
MAX_DEFINITIONS = 6
DOCUMENTS = "documents:"

# A search's passages, and why each silent stage was silent: its own, whatever other searches run meanwhile.
Found = namedtuple("Found", "hits silent")
# A search's lists before their fusion: the words the words-matching stages were asked, each stage's list, the
# vectors' scores over the whole matrix (part ids, cosines) or None, and the silences.
Listed = namedtuple("Listed", "worded lists scores silent")
STAGES = ("symbols", "lexical", "dense")


def fuse(lists):
    """The parts of ``lists`` by their reciprocal ranks (K): (the part ids in order, their fused scores, why each)."""
    fused, why = {}, {}
    for stage, ranked in lists.items():
        for place, (part_id, _score) in enumerate(ranked, 1):
            fused[part_id] = fused.get(part_id, 0.0) + 1.0 / (K + place)
            why.setdefault(part_id, []).append(f"{stage}#{place}")
    return sorted(fused, key=lambda i: (-fused[i], i)), fused, why


def _unique(hits):
    """``hits`` with each part once, the first kept."""
    seen, out = set(), []
    for hit in hits:
        if hit["part"] not in seen:
            seen.add(hit["part"])
            out.append(hit)
    return out


def _by_head(hits, ranks, pool=POOL):
    """The first ``pool`` passages sorted (stable) by their file's rank in a value head's order (``ranks``: (source,
    path) -> rank; two sources may hold one path), a passage of a file that is no candidate after them; the others as
    they came."""
    last = len(ranks)
    return sorted(hits[:pool], key=lambda hit: ranks.get((hit["source"], hit["path"]), last)) + hits[pool:]


def _top(scored, n):
    import numpy as np

    ids, scores = scored
    order = np.argsort(-scores, kind="stable")[:n]
    return [(ids[j], float(scores[j])) for j in order]


class Searcher:
    # bm25 weights of the token index's columns: path, body, words of the identifiers, what the code says.
    WEIGHTS = (1.0, 1.0, 1.0, 1.0)
    # The share of its bm25 a part of the tests keeps in the full text's ranking (1.0: no discount).
    TESTS_KEEP = 0.7
    # What a document's best part gains from its own second and third best parts, and from the best of its first three
    # (a title, a summary). Its best part alone: raised whole, a document would fill the list. Measured on 600 sentences
    # that cite one article among 13,077: the article met in the first ten passages 0.74 -> 0.81 of the time. Documents
    # only: on a repository's code the fused list lost by it.
    REST, OPENING = 0.3, 0.3
    READ_THROUGH = (".pdf", ".docx", ".txt")
    # The matches read before that ranking.
    MATCHES = 1000

    def __init__(self, store, allow=("public", "private"), lexical_query=None, timeout_s=120.0, bridge=None,
                 reranker=None, readers=None, sources=None, stop=None, head=None, deep=None):
        """``bridge`` (``bridge.Bridge``) gives the words-matching lists their English and a second, rewritten,
        full-text list; ``reranker`` (``rerank.Reranker``) judges the first passages when a search asks it;
        ``readers`` read a source of documents (``Indexer.readers``); ``sources``, when given, the names of the only
        sources every stage and every citation read back may read (the agent's tool: those of the run's workspace);
        ``stop`` (a ``threading.Event``), once set, leaves out the stages that would call the encoder or the judge
        (a chat turn past its deadline), said; ``head`` (``value.shipped_head``: a ``value.Shipped``, or a
        ``value.Refused`` said by each search), the value head that orders the files of a search of every stage;
        ``deep`` (``deep.Deep``), the deep search that reorders the head's first files."""
        if bridge is not None and lexical_query is not None:
            raise ValueError("a searcher takes a bridge or a lexical_query, not both: the bridge gives the words")
        self.store = store
        self.allow = tuple(allow)
        self.sources = None if sources is None else tuple(sources)
        self.lexical_query = lexical_query
        self.timeout_s = timeout_s
        self.bridge, self.reranker, self.readers = bridge, reranker, readers
        self._documents = {}    # the lines of the documents this searcher read (``source_lines``)
        self.stop = stop
        self.head = head
        self.deep = deep
        self.silent = {}
        self._searching = threading.local()     # the silences of the search this thread runs (``find``)

    def _filter(self):
        """The sensitivity filter as SQL over the part's source (``s``), and its values -- with ``sources``, the
        sources named too: applied in each stage's own query, before its limit, so a source this searcher may not
        read neither shows a part nor pushes a readable one out."""
        clause, values = f"s.sensitivity IN ({','.join('?' * len(self.allow))})", tuple(self.allow)
        if self.sources is not None:
            clause += f" AND s.name IN ({','.join('?' * len(self.sources))})" if self.sources else " AND 0"
            values += self.sources
        return clause, values

    def lexical(self, query, n=DEPTH):
        terms = question_terms(query)
        if not terms:
            return []
        weights = ", ".join(str(float(w)) for w in self.WEIGHTS)
        allowed, values = self._filter()
        rows = self.store.db.execute(
            f"SELECT fts.rowid, bm25(fts, {weights}) AS r, p.file, f.path FROM fts JOIN part p ON p.id = fts.rowid "
            f"JOIN file f ON f.id = p.file JOIN source s ON s.id = f.source WHERE fts MATCH ? AND {allowed} "
            f"ORDER BY r LIMIT ?", (match_expression(terms), *values, max(n * 2, self.MATCHES))).fetchall()
        kept = [(part_id, -score * (self.TESTS_KEEP if path.startswith("tests/") or "/tests/" in path else 1.0), file_id)
                for part_id, score, file_id, path in rows]
        kept.sort(key=lambda x: -x[1])
        return self._documents_by_whole(kept, {row[2] for row in rows if row[3].lower().endswith(self.READ_THROUGH)})[:n]

    def _documents_by_whole(self, found, documents):
        """``[(part, score)]`` of ``found`` (part, score, file; the best first): the parts of ``documents`` ordered
        again among the places they hold, each document's best part raised by what else of it matched (``REST``,
        ``OPENING``); every other part keeps its place, and each place its score."""
        of_file = {}
        for part_id, score, file_id in found:
            if file_id in documents:
                of_file.setdefault(file_id, []).append((part_id, score))
        opening, files = {}, list(of_file)
        for at in range(0, len(files), 500):
            asked = files[at:at + 500]
            opening.update(self.store.db.execute(
                f"SELECT file, MIN(id) FROM part WHERE file IN ({','.join('?' * len(asked))}) GROUP BY file", asked))
        raised = []
        for file_id, parts in of_file.items():
            said = max((score for part_id, score in parts if part_id < opening[file_id] + 3), default=0.0)
            best, score = parts[0]
            raised.append((best, score + self.REST * sum(score for _i, score in parts[1:3]) + self.OPENING * said))
            raised.extend(parts[1:])
        order = iter(sorted(raised, key=lambda x: -x[1]))
        return [(next(order)[0] if file_id in documents else part_id, score) for part_id, score, file_id in found]

    def symbols(self, query, n=20):
        found = []
        allowed, values = self._filter()
        for name in identifiers(query):
            # A name defined too often says little: counted over the definitions this caller may read alone.
            rows = self.store.db.execute(
                f"SELECT y.part FROM symbol y JOIN part p ON p.id = y.part JOIN file f ON f.id = p.file "
                f"JOIN source s ON s.id = f.source WHERE y.name = ? AND {allowed} LIMIT ?",
                (name, *values, MAX_DEFINITIONS + 1)).fetchall()
            if len(rows) <= MAX_DEFINITIONS:
                found.extend(r[0] for r in rows if r[0] not in found)
        return [(i, 1.0) for i in found][:n]

    def _matrix(self):
        """(encoder's {key, card}, part ids, matrix) of the active encoder, as the store holds it for the sets of
        sensitivities and of sources this searcher may read (``Store.matrices``, whatever their order), read again when
        the store's
        generation moved; None when a pass of this process holds the store past the searcher's ``timeout_s`` (its
        rows are read under the store's lock, never in the middle of a pass)."""
        if not self.store.lock.acquire(timeout=self.timeout_s):
            return None
        try:
            generation = self.store.generation()
            key = (tuple(sorted(set(self.allow))),
                   None if self.sources is None else tuple(sorted(set(self.sources))))
            held = self.store.matrices.get(key)
            if held is None or held[0] != generation:
                active = self.store.active_encoder()
                ids, matrix = [], None
                if active is not None:
                    allowed, values = self._filter()
                    rows = self.store.db.execute(
                        "SELECT p.id, v.data FROM part p JOIN vector v ON v.embed_sha = p.embed_sha AND v.encoder = "
                        f"? JOIN file f ON f.id = p.file JOIN source s ON s.id = f.source WHERE {allowed} ORDER BY "
                        "p.id", (active["key"], *values)).fetchall()
                    ids, matrix = [r[0] for r in rows], from_blobs([r[1] for r in rows], active["card"]["dim"])
                held = (generation, active, ids, matrix)
                self.store.matrices[key] = held
        finally:
            self.store.lock.release()
        return held[1:]

    def dense(self, query, n=DEPTH):
        scored = self._scores(query)
        return [] if scored is None else _top(scored, n)

    def _scores(self, query):
        """(part ids, cosines) of ``query`` over the whole matrix of the active encoder, or None, the stage's silence
        said."""
        import numpy as np

        silent = getattr(self._searching, "silent", None)
        silent = self.silent if silent is None else silent
        held = self._matrix()
        if held is None:
            silent["dense"] = f"a pass holds the store past {self.timeout_s:g} s: the vectors are left out"
            return None
        active, ids, matrix = held
        self._searching.read = active       # the encoder of the vectors scored: the value head checks it is its own
        if active is None:
            silent["dense"] = "no encoder is active: no vector pass has completed"
            return None
        if not ids:
            silent["dense"] = f"the active encoder {active['key']} has no vector this search may read"
            return None
        if self.stop is not None and self.stop.is_set():      # checked after the matrix, which may outlast it
            silent["dense"] = "the search's deadline passed: the vectors are left out"
            return None
        try:
            vector = Embedder(Encoder(**active["card"]), self.timeout_s).query(query)
        except VectorError as exc:
            silent["dense"] = str(exc)
            return None
        # The question's vector comes as its unit vector (normalized in double precision): a cast never overflows.
        return ids, matrix @ np.asarray(vector, dtype=np.float32)

    def search(self, query, k=10, stages=("symbols", "lexical", "dense"), rerank=False):
        """The fused, cited passages, k at most (``find``'s); the silences kept on the searcher, the last search's."""
        found = self.find(query, k, stages, rerank)
        self.silent = found.silent
        return found.hits

    def lists(self, query, stages=STAGES):
        """``Listed``: the lists of this search's stages before their fusion, the vectors' scores over the whole
        matrix, and the silences of this search's own stages -- what ``find`` fuses, for the traits of its files."""
        silent = {}
        outer = getattr(self._searching, "silent", None)
        self._searching.silent = silent
        try:
            worded, lists, scores = self._lists(query, stages, silent, whole=True)
            return Listed(worded, lists, scores, silent)
        finally:
            self._searching.silent = outer

    def find(self, query, k=10, stages=("symbols", "lexical", "dense"), rerank=False):
        """``Found``: the fused, cited passages, k at most -- with ``rerank``, the first ones judged by the
        reranker --, and the silences of this search's own stages."""
        silent = {}
        outer = getattr(self._searching, "silent", None)     # a search run inside another's, on this thread
        self._searching.silent = silent
        try:
            return self._find(query, k, stages, rerank, silent)
        finally:
            self._searching.silent = outer

    def _lists(self, query, stages, silent, whole=False):
        worded = query
        if self.bridge is not None and ("symbols" in stages or "lexical" in stages):
            worded = self.bridge.english(query, silent)
        elif self.lexical_query:
            worded = self.lexical_query(query)
        # A question the bridge put into English is asked in both: a source written in the question's own language holds
        # the words typed, never their translation.
        both = self.bridge is not None and worded != query
        lists = {}
        if "symbols" in stages:
            lists["symbols"] = self.symbols(f"{query}\n{worded}" if both else worded)
        if "lexical" in stages:
            lists["lexical"] = self.lexical(f"{worded}\n{query}" if both else worded)
            said = self.bridge.rewritten(query, silent) if self.bridge is not None else ""
            if said and said != worded:
                lists["rewritten"] = self.lexical(said)
        scores = None
        if "dense" in stages:
            # left out once ``stop`` is set (``dense``)
            if whole:
                scores = self._scores(query)
                lists["dense"] = [] if scores is None else _top(scores, DEPTH)
                # The caller's own ids: the matrix's are the store's, shared by its searchers.
                scores = None if scores is None else (list(scores[0]), scores[1])
            else:
                lists["dense"] = self.dense(query)
        return worded, lists, scores

    def _head_plan(self, stages, silent):
        """The value head this search applies, or None: none given, a search the caller asked without every stage, or
        one it may not apply, said in ``silent["value"]`` -- refused, another set of traits, the bridge's rewritten
        list on, no encoder active or another one than the card it names (its name included), a source's texts
        embedded under another header."""
        if self.head is None or not set(STAGES) <= set(stages):
            return None
        from . import value
        from .traits import TRAITS

        kept = "the passages keep their fused order"
        if isinstance(self.head, value.Refused):
            silent["value"] = f"{self.head.why}: {kept}"
            return None
        shipped = self.head
        if tuple(shipped.head.traits) != TRAITS:
            silent["value"] = f"the value head reads other traits than the search gives: {kept}"
            return None
        if getattr(getattr(self.bridge, "settings", None), "rewrite", False):
            silent["value"] = f"the bridge's rewritten list is on, and the value head was learned under three: {kept}"
            return None
        active = self.store.active_encoder()
        if active is None or active["card"] != shipped.card:
            now = "no encoder" if active is None else f"the encoder {active['key']}"
            silent["value"] = (f"the store reads {now}, not {shipped.card['model']} whose vectors the value head was "
                               f"learned with: {kept}")
            return None
        allowed, values = self._filter()
        # Read straight from the meta table: SW10 counts every Store.meta reference as a write site, and this reads.
        headers = dict(self.store.db.execute("SELECT key, value FROM meta WHERE key LIKE 'header:%'"))
        for (source_id,) in self.store.db.execute(
                f"SELECT DISTINCT s.id FROM source s JOIN file f ON f.source = s.id WHERE {allowed}", values):
            if headers.get(f"header:{source_id}") != shipped.header:
                silent["value"] = (f"a source's texts are embedded under another header than {shipped.header!r}, "
                                   f"the value head's: {kept}")
                return None
        return shipped

    def _head_ranks(self, shipped, listed, silent):
        """{(source, path): rank} of the candidate files in the value head's order, or None, said: the vectors or the
        traits silent, a fourth list, a row the head cannot score."""
        from . import traits, value

        kept = "the passages keep their fused order"
        if "dense" in silent or "rewritten" in listed.lists:
            silent["value"] = f"the value head reads the three lists, the vectors' among them: {kept}"
            return None
        read = getattr(self._searching, "read", None)
        if read is None or read["card"] != shipped.card:
            now = "no encoder" if read is None else f"the encoder {read['key']}"
            silent["value"] = f"the vectors were read under {now}, not {shipped.card['model']}: {kept}"
            return None
        found = traits.rows_of(self, listed, traits.DEPTH)
        if "traits" in found.silent:
            silent["traits"] = found.silent["traits"]
            silent["value"] = f"the candidates' traits are not whole: {kept}"
            return None
        try:
            ranked = value.order(shipped.head, found.rows)
        except ValueError as exc:
            silent["value"] = f"{exc}: {kept}"
            return None
        return {tuple(found.files[i]): place for place, i in enumerate(ranked)}

    def _deep_choice(self, query, ranks, scores, silent):
        """(the files the deep search chose, in its order, each with the parts it was shown) or None, why said: the
        head's first ``deep.SHOWN`` files, each with its ``deep.PARTS`` parts closest to the question by the
        vectors' cosine (stable, a part without a vector last), each part's signature read from its source through
        the store."""
        from . import deep

        files = sorted(ranks, key=ranks.get)[:deep.SHOWN]
        cosine = {} if scores is None else {i: float(s) for i, s in zip(scores[0], scores[1])}
        allowed, values = self._filter()
        shown, read = [], {}
        for source, path in files:
            ids = [row[0] for row in self.store.db.execute(
                f"SELECT p.id FROM part p JOIN file f ON f.id = p.file JOIN source s ON s.id = f.source "
                f"WHERE s.name = ? AND f.path = ? AND {allowed} ORDER BY p.id", (source, path, *values))]
            closest = sorted(ids, key=lambda i: -cosine.get(i, float("-inf")))[:deep.PARTS]
            signatures = []
            for part_id in closest:
                cited = self.cite(part_id, 0.0, [])
                if cited is None:
                    signatures.append("")
                    continue
                if (source, path) not in read:
                    read[(source, path)] = self.lines(cited)
                lines = read[(source, path)]
                signatures.append(deep.signature(lines[cited["first"] - 1:cited["last"]]) if lines else "")
            shown.append(((source, path), closest, signatures))
        picks = self.deep.choose(query, [(key[1], signatures) for key, _ids, signatures in shown], silent, self.stop)
        return None if picks is None else [(shown[i][0], shown[i][1]) for i in picks]

    def _deep_hits(self, chosen, order, fused, why, ranks, k):
        """The passages of a deep search: the parts each chosen file was shown with, in its order, then the head's
        POOL in its order, none twice, a part gone since the index was read left out, k at most. With k at most 10
        and five files of three parts, the head's are seldom reached: as meant."""
        hits = []
        for place, (_key, part_ids) in enumerate(chosen, 1):
            for part_id in part_ids:
                cited = self.cite(part_id, fused.get(part_id, 0.0), list(why.get(part_id, [])) + [f"deep#{place}"])
                if cited is not None:
                    hits.append(cited)
        cited = (self.cite(part_id, fused[part_id], why[part_id]) for part_id in order[:POOL * 4])
        pool = _by_head(list(itertools.islice((c for c in cited if c is not None), POOL)), ranks)
        return _unique(hits + pool)[:max(0, k)]

    def _find(self, query, k, stages, rerank, silent):
        self._searching.read = None
        shipped = self._head_plan(stages, silent) if k > 0 else None
        worded, lists, scores = self._lists(query, stages, silent, whole=shipped is not None)
        order, fused, why = fuse(lists)
        ranks = None
        if shipped is not None:
            ranks = self._head_ranks(shipped, Listed(worded, lists, scores, silent), silent)
        chosen = None
        if self.deep is not None and k > 0:
            if ranks is None:
                silent["deep"] = "the value head did not order the files, and its order alone feeds the deep search"
            else:
                chosen = self._deep_choice(query, ranks, scores, silent)
        if chosen is not None:
            if rerank:
                silent["rerank"] = "the deep search chose the files: the judge is not asked"
            return Found(self._deep_hits(chosen, order, fused, why, ranks, k), silent)
        # A part gone since the index was read gives no citation: the next ones take its place, k at most -- or as
        # many as the reranker judges, before the cut to k; under a value head, POOL at least, sorted by it.
        judging = rerank and self.reranker is not None
        if rerank and self.reranker is None:
            silent["rerank"] = "no reranker: the passages keep their order"
        want = 0 if k <= 0 else max(k, self.reranker.settings.depth if judging else 0)
        need = want if ranks is None else max(want, POOL)
        cited = (self.cite(part_id, fused[part_id], why[part_id]) for part_id in order[:need * 4])
        hits = list(itertools.islice((c for c in cited if c is not None), need))
        if ranks is not None:
            hits = _by_head(hits, ranks)[:want]
        if judging and hits and self.stop is not None and self.stop.is_set():
            silent["rerank"] = "the search's deadline passed: the passages keep their order"
        elif judging and hits:
            hits = self.reranker(query, hits, self.read, silent)
        return Found(hits[:max(0, k)], silent)

    def held_root(self, citation):
        """The root the store holds for the source a citation names, when the citation is one the store holds: the
        path one of that source's files, the source one this searcher may read, its lines whole numbers in order
        (1 <= first <= last), its sha256 a text; else None. Never the root the citation carries: a model writes the
        citations it hands back, and a file the walk skipped (a secret one) or a source it may not read is never read
        for it."""
        try:
            source, path, first, last, sha = (citation[key] for key in ("source", "path", "first", "last", "sha256"))
        except (KeyError, TypeError):
            return None
        if not all(type(n) is int for n in (first, last)) or not 1 <= first <= last:
            return None
        if not all(isinstance(text, str) for text in (source, path, sha)):
            return None
        try:
            source.encode("utf-8")
            path.encode("utf-8")
        except UnicodeEncodeError:
            return None         # a lone surrogate (JSON can carry one): no name the store holds
        allowed, values = self._filter()
        row = self.store.db.execute(
            f"SELECT s.root FROM file f JOIN source s ON s.id = f.source WHERE s.name = ? AND f.path = ? AND "
            f"{allowed}", (source, path, *values)).fetchone()
        return None if row is None else row[0]

    def lines(self, citation):
        """The lines of a citation's file, read through the store (``held_root``) as the index read them; None for a
        citation the store does not hold, or a file that cannot be read now."""
        root = self.held_root(citation)
        return None if root is None else self.source_lines(root, citation["path"])

    def source_lines(self, root, path):
        """``source_lines`` of a file of the store, a document's text read from what the store keeps of it
        (``index.held_lines``), once for each state of the file this searcher meets."""
        if root.startswith(DOCUMENTS) or pages.kind_of(path) is None:
            return source_lines({"root": root, "path": path}, self.readers)
        from .index import held_lines

        try:
            st = os.stat(os.path.join(root, path))
        except OSError:
            return None
        key = (root, path, st.st_size, st.st_mtime_ns)
        if key not in self._documents:
            self._documents[key] = held_lines(self.store, root, path)
        return self._documents[key]

    def read(self, citation):
        """The text of a citation's lines while its source still says it, read through the store (``lines``) -- of one
        long line, the run the part is (``chunk.run_of``) --, else None."""
        lines = self.lines(citation)
        if lines is None or citation["last"] > len(lines):
            return None         # lines the file does not hold are no text of it
        body = "\n".join(lines[citation["first"] - 1:citation["last"]])
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != citation["sha256"]:
            return None
        return body_of(str(citation.get("kind", "")), lines, citation["first"], citation["last"])

    def verify(self, citation):
        """``verify`` of a citation read through the store: 'unknown' when the store holds no such file of a source
        this searcher may read, or its lines are not whole numbers in order, or it carries no sha256 (``held_root``);
        'modified' when the file holds fewer lines than it cites; else 'fresh', 'modified', 'gone' or 'unchecked',
        read under the store's root."""
        from .index import inside

        root = self.held_root(citation)
        if root is None:
            return "unknown"
        lines = self.lines(citation)
        if lines is not None and citation["last"] > len(lines):
            return "modified"
        if pages.kind_of(citation["path"]) is not None and not root.startswith(DOCUMENTS):
            if lines is None:   # its text is known by the index pass alone: a file still there has changed since
                return "modified" if inside(root, Path(root) / citation["path"]) and os.path.isfile(
                    os.path.join(root, citation["path"])) else "gone"
            return _state(citation, lines)
        return verify(dict(citation, root=root), self.readers)

    def cite(self, part_id, score, why):
        """The citation of a part, or None when a pass removed it since a stage found it."""
        row = self.store.db.execute(
            "SELECT f.path, p.first, p.last, p.kind, p.symbol, p.sha256, s.root, s.name FROM part p JOIN file f "
            "ON f.id = p.file JOIN source s ON s.id = f.source WHERE p.id = ?", (part_id,)).fetchone()
        if row is None:
            return None
        path, first, last, kind, symbol, sha, root, source = row
        return {"part": part_id, "source": source, "root": root, "path": path, "first": first, "last": last,
                "kind": kind, "symbol": symbol, "sha256": sha, "score": round(score, 6), "why": why}


def verify(citation, readers=None):
    """'fresh' when the source's lines still hash to the citation's sha256; 'modified' when they do not; 'gone'
    when the file is not there. A source of documents is read through ``readers[NAME]`` (``Indexer.readers``);
    without one, nothing can be checked: 'unchecked', never 'fresh'. The citation's root and path are read as it
    carries them: for the caller's own citations; one a model handed back goes through ``Searcher.verify``."""
    from .index import UNKNOWN

    root = citation["root"]
    if root.startswith(DOCUMENTS):
        reader = (readers or {}).get(root[len(DOCUMENTS):])
        if reader is None or reader(citation["path"]) is UNKNOWN:
            return "unchecked"      # no reader, or one of an indexer that never held this document
    lines = source_lines(citation, readers)
    if lines is None:
        return "gone"
    return _state(citation, lines)


def _state(citation, lines):
    body = "\n".join(lines[citation["first"] - 1:citation["last"]])
    return "fresh" if hashlib.sha256(body.encode("utf-8")).hexdigest() == citation["sha256"] else "modified"


def source_lines(citation, readers=None):
    """The lines of a citation's file as its source holds them now, read as the index read them (``\\r`` kept),
    or None when they cannot be had: a link, a path out of the root, not a regular file, past the size bound
    (``index.file_lines``)."""
    from .index import UNKNOWN, file_lines

    root = citation["root"]
    if root.startswith(DOCUMENTS):
        reader = (readers or {}).get(root[len(DOCUMENTS):])
        text = reader(citation["path"]) if reader is not None else None
        return None if text is None or text is UNKNOWN else lines_of(text)
    return file_lines(root, citation["path"])
